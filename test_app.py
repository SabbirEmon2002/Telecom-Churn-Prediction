from pathlib import Path
from streamlit.testing.v1 import AppTest
APP = str(Path(__file__).with_name("app.py").resolve())

def form(tenure, internet, contract):
    a = AppTest.from_file(APP, default_timeout=60).run()
    a.slider[0].set_value(tenure)
    pick = lambda l: next(s for s in a.selectbox if s.label == l)
    pick("Internet service").select(internet); pick("Contract").select(contract); a.run()
    a.button[0].click().run()
    assert not a.exception
    risk = [e.value for e in list(a.error) + list(a.warning) + list(a.success)]
    print((tenure, internet, contract), a.metric[0].value, risk, [m.value for m in a.markdown if "Likely to" in m.value])
    return risk[0]

import io, json, sys
import joblib, numpy as np, pandas as pd

HERE = Path(APP).parent
INFO = json.loads((HERE / "metrics.json").read_text())
CUT = INFO["threshold"]

def base(**change):
    row = dict(gender="Female", SeniorCitizen=0, Partner="No", Dependents="No", tenure=0, PhoneService="Yes", MultipleLines="No",
        InternetService="DSL", OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No", TechSupport="No", StreamingTV="No",
        StreamingMovies="No", Contract="Two year", PaperlessBilling="No", PaymentMethod="Mailed check", MonthlyCharges=50.0, TotalCharges=" ")
    row.update(change)
    return row

def run_batch(text, fake_p=None):
    """Run the real app with `text` as the uploaded CSV. fake_p fixes the model probability for boundary tests."""
    use_fake = fake_p is not None  # decided here, so the generated code never compares a number with "is not"
    code = f"""
import io, runpy, joblib, numpy as np, streamlit as st
upload, load = st.file_uploader, joblib.load
class Fixed:
    def __init__(self, m): self.m = m
    def __getattr__(self, n): return getattr(self.m, n)
    def predict_proba(self, x): return np.array([[1 - {fake_p!r}, {fake_p!r}]] * len(x))
    def predict(self, x): return np.array([int({fake_p!r} >= self.m.best_threshold_)] * len(x))
st.cache_resource.clear()
st.file_uploader = lambda *a, **k: io.StringIO({text!r})
if {use_fake!r}: joblib.load = lambda path: Fixed(load(path))
try: runpy.run_path({APP!r}, run_name="__main__")
finally:
    st.file_uploader, joblib.load = upload, load
    st.cache_resource.clear()
"""
    a = AppTest.from_string(code, default_timeout=120).run()
    assert not a.exception, a.exception
    return a

def csv(**change): return pd.DataFrame([base(**change)]).to_csv(index=False)
def result(text, fake_p=None):
    a = run_batch(text, fake_p)
    assert not a.error, [e.value for e in a.error]
    return a.dataframe[0].value
def rejects(text, word):
    a = run_batch(text)
    messages = " ".join(e.value for e in a.error)
    assert word in messages and not a.dataframe, messages

def existing_risk(tenure, internet, contract, expected):
    assert form(tenure, internet, contract) == expected

def blank_total():
    assert result(csv())["ChurnProbability"][0] == result(csv(TotalCharges=0.0))["ChurnProbability"][0]

def valid_batch():
    d = result(pd.DataFrame([base(), base(tenure=72, TotalCharges=3600)]).to_csv(index=False))
    assert len(d) == 2 and d["ChurnProbability"].between(0, 1).all()
    assert (d["Prediction"] == np.where(d["ChurnProbability"] >= CUT, "Likely to Leave", "Likely to Stay")).all()

def full_dataset():
    path = HERE / "original_dataset.csv"
    if not path.exists(): path = HERE.parent / "Dataset" / "original_dataset.csv"  # layout used inside the notebooks
    d = result(path.read_text())  # has extra customerID and Churn columns
    assert len(d) == 7043 and {"ChurnProbability", "Risk", "Prediction"} <= set(d.columns)

def boundary(p, risk, label):
    d = result(csv(), p)
    assert (d["Risk"][0], d["Prediction"][0]) == (risk, label), d[["Risk", "Prediction"]].values

def threshold_matches():
    assert CUT == joblib.load(HERE / "model.pkl").best_threshold_

def total_updates():
    a = AppTest.from_file(APP, default_timeout=60).run()
    total = lambda: next(n for n in a.number_input if n.label == "Total charges").value
    monthly = lambda: next(n for n in a.number_input if n.label == "Monthly charges")
    a.slider[0].set_value(10).run(); assert total() == 950
    monthly().set_value(50.0).run(); assert total() == 500
    a.checkbox[0].uncheck().run()
    next(n for n in a.number_input if n.label == "Total charges").set_value(777.0).run()
    a.slider[0].set_value(20).run(); assert total() == 777
    a.checkbox[0].check().run(); assert total() == 1000

L, S = "Likely to Leave", "Likely to Stay"

# ---------------------------------------------------------------------------------------------
# Added tests: individual (form) prediction, invalid form input, batch vs model, saved model vs metrics.json
# ---------------------------------------------------------------------------------------------
MODEL = joblib.load(HERE / "model.pkl")
COLS = list(MODEL.feature_names_in_)
level = lambda p: "High" if p >= 0.6 else "Medium" if p >= CUT else "Low"
NO_NET = {k: "No internet service" for k in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]}
# what the Predict form shows when the page first opens
FORM_DEFAULT = dict(gender="Female", SeniorCitizen=0, Partner="No", Dependents="No", tenure=2, PhoneService="Yes", MultipleLines="No",
    InternetService="Fiber optic", OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No", TechSupport="No", StreamingTV="No",
    StreamingMovies="No", Contract="Month-to-month", PaperlessBilling="Yes", PaymentMethod="Electronic check", MonthlyCharges=95.0)
# the three customers used at the end of notebook 06 (metrics.json["scenarios"])
NB = dict(FORM_DEFAULT, StreamingTV="Yes", StreamingMovies="Yes")
SCENARIOS = [NB,
    dict(NB, InternetService="DSL", Contract="One year", tenure=24, MonthlyCharges=65.0),
    dict(NB, InternetService="DSL", OnlineSecurity="Yes", TechSupport="Yes", Contract="Two year", PaymentMethod="Credit card (automatic)", tenure=60, MonthlyCharges=70.0)]

def with_total(row): return dict(row, TotalCharges=row["tenure"] * row["MonthlyCharges"])
def direct_p(row): return float(MODEL.predict_proba(pd.DataFrame([with_total(row)])[COLS])[0, 1])

def fill_form(a, row):
    """Set every control of the Predict form to `row`, like a person would."""
    sel = lambda label: next(s for s in a.selectbox if s.label == label)
    a.slider[0].set_value(row["tenure"]).run()
    sel("Gender").select(row["gender"]); sel("Partner").select(row["Partner"]); sel("Dependents").select(row["Dependents"])
    sel("Senior citizen").select("Yes" if row["SeniorCitizen"] else "No")
    sel("Phone service").select(row["PhoneService"]); sel("Internet service").select(row["InternetService"]); a.run()  # unlocks the dependent boxes
    sel("Multiple lines").select(row["MultipleLines"])
    for k in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]: sel(k).select(row[k])
    sel("Contract").select(row["Contract"]); sel("Paperless billing").select(row["PaperlessBilling"]); sel("Payment method").select(row["PaymentMethod"])
    next(n for n in a.number_input if n.label == "Monthly charges").set_value(row["MonthlyCharges"]); a.run()

def predict_shown(a): return any(m.label == "Churn probability" for m in a.metric)
def banner(a): return [e.value for e in list(a.error) + list(a.warning) + list(a.success)][0]

def form_matches_model(row):
    a = AppTest.from_file(APP, default_timeout=60).run(); fill_form(a, row)
    assert not predict_shown(a), "a prediction appeared before the button was clicked"
    a.button[0].click().run()
    assert not a.exception and predict_shown(a), "button click did not produce a prediction"
    p = direct_p(row)
    shown = next(m.value for m in a.metric if m.label == "Churn probability")
    assert shown == f"{p:.1%}" and banner(a) == f"{level(p)} risk", (shown, banner(a), p)

def form_matches_notebook():
    for row, expected in zip(SCENARIOS, INFO["scenarios"]):
        assert abs(direct_p(row) - expected) < 1e-9, (direct_p(row), expected)
        form_matches_model(row)

def form_no_internet_no_phone():
    form_matches_model(dict(FORM_DEFAULT, PhoneService="No", MultipleLines="No phone service", InternetService="No", tenure=0, MonthlyCharges=20.0, **NO_NET))

def form_invalid(widget, label, bad):
    """Force one control to return an impossible value, click Predict, expect an error and NO prediction."""
    code = f"""
import runpy, streamlit as st
orig = st.{widget}
st.{widget} = lambda l, *a, **k: {bad!r} if l == {label!r} else orig(l, *a, **k)
try: runpy.run_path({APP!r}, run_name="__main__")
finally: st.{widget} = orig
"""
    a = AppTest.from_string(code, default_timeout=60).run(); a.button[0].click().run()
    assert not a.exception
    assert a.error and all(e.value.startswith("Form input:") for e in a.error), [e.value for e in a.error]
    assert not predict_shown(a), "a prediction was shown for invalid input"

def batch_three_risks():
    rows = [with_total(NB), with_total(dict(FORM_DEFAULT, InternetService="DSL", tenure=24)), with_total(SCENARIOS[2])]
    d = result(pd.DataFrame(rows).to_csv(index=False))
    assert list(d["Risk"]) == ["High", "Medium", "Low"], list(d["Risk"])
    assert list(d["Prediction"]) == [L, L, S], list(d["Prediction"])

def batch_matches_model():
    test = pd.read_csv(HERE / "test.csv")
    d = result(test.drop(columns="Churn").to_csv(index=False))
    assert len(d) == len(test) and np.allclose(d["ChurnProbability"], MODEL.predict_proba(test[COLS])[:, 1], atol=1e-12)

def saved_model_matches_metrics():
    from sklearn import metrics as m
    test = pd.read_csv(HERE / "test.csv"); y = test["Churn"].astype(int); X = test[COLS]  # test.csv stores Churn as 0/1
    pred, proba = MODEL.predict(X), MODEL.predict_proba(X)[:, 1]
    mine = dict(Accuracy=m.accuracy_score(y, pred), Precision=m.precision_score(y, pred), Recall=m.recall_score(y, pred), F1=m.f1_score(y, pred), ROC_AUC=m.roc_auc_score(y, proba))
    for k, v in mine.items(): assert abs(v - INFO["final"][k]) < 1e-9, (k, v, INFO["final"][k])
    assert m.confusion_matrix(y, pred).tolist() == INFO["cm"]

TESTS = [
    ("form: High risk", lambda: existing_risk(2, "Fiber optic", "Month-to-month", "High risk")),
    ("form: Medium risk", lambda: existing_risk(24, "DSL", "Month-to-month", "Medium risk")),
    ("form: Low risk", lambda: existing_risk(60, "DSL", "Two year", "Low risk")),
    ("form: total charges updates", total_updates),
    ("blank TotalCharges equals 0.0", blank_total),
    ("valid batch", valid_batch),
    ("extra columns, full dataset", full_dataset),
    ("threshold equals model's", threshold_matches),
    ("just below threshold", lambda: boundary(float(np.nextafter(CUT, 0)), "Low", S)),
    ("at threshold", lambda: boundary(CUT, "Medium", L)),
    ("just below 60%", lambda: boundary(float(np.nextafter(0.6, 0)), "Medium", L)),
    ("at 60%", lambda: boundary(0.6, "High", L)),
    ("empty file", lambda: rejects("", "empty")),
    ("header only", lambda: rejects(csv().splitlines()[0], "empty")),
    ("missing column", lambda: rejects(pd.DataFrame([base()]).drop(columns="Contract").to_csv(index=False), "Missing columns: Contract")),
]
BAD = [("tenure", -1), ("tenure", 73), ("tenure", "abc"), ("MonthlyCharges", -5), ("MonthlyCharges", "abc"), ("TotalCharges", -1),
       ("TotalCharges", "abc"), ("SeniorCitizen", 2), ("InternetService", "Cable"), ("Contract", "Weekly")]
TESTS += [(f"reject {k}={v}", lambda k=k, v=v: rejects(csv(**{k: v}), k)) for k, v in BAD]
TESTS += [("reject blank TotalCharges, tenure 5", lambda: rejects(csv(tenure=5), "TotalCharges"))]

TESTS += [
    ("form: results match model (3 notebook scenarios, High/Low/Low)", form_matches_notebook),
    ("form: Medium risk matches model", lambda: form_matches_model(dict(FORM_DEFAULT, InternetService="DSL", tenure=24))),
    ("form: no phone / no internet customer", form_no_internet_no_phone),
    ("form: invalid monthly charges blocked", lambda: form_invalid("number_input", "Monthly charges", -5.0)),
    ("form: invalid tenure blocked", lambda: form_invalid("slider", "Tenure (months)", 99)),
    ("form: invalid contract blocked", lambda: form_invalid("selectbox", "Contract", "Weekly")),
    ("batch: High, Medium and Low rows", batch_three_risks),
    ("batch: test.csv equals model output", batch_matches_model),
    ("saved model reproduces metrics.json", saved_model_matches_metrics),
]

failed = 0
for name, test in TESTS:
    try: test(); print("PASS", name)
    except Exception as e: failed += 1; print("FAIL", name, "->", str(e)[:200])
print(f"{len(TESTS) - failed} passed, {failed} failed")
sys.exit(1 if failed else 0)
