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
if {fake_p!r} is not None: joblib.load = lambda path: Fixed(load(path))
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
    d = result((HERE.parent / "Dataset" / "original_dataset.csv").read_text())  # has extra customerID and Churn columns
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

failed = 0
for name, test in TESTS:
    try: test(); print("PASS", name)
    except Exception as e: failed += 1; print("FAIL", name, "->", str(e)[:200])
print(f"{len(TESTS) - failed} passed, {failed} failed")
sys.exit(1 if failed else 0)
