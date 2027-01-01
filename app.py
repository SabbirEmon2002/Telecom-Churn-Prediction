import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


HERE = Path(__file__).parent

st.set_page_config(
    page_title="ChurnGuard",
    page_icon="📡",
    layout="wide"
)

TEXT, TEAL, BG, CARD = "#E8F1FA", "#22C3C9", "#0A1220", "#132138"
RED, AMBER, GREEN = "#FF6B6B", "#FFC247", "#3DDC97"

for key, value in {
    "base": "dark", "primaryColor": TEAL, "backgroundColor": BG,
    "secondaryBackgroundColor": "#1B2D4A", "textColor": TEXT,
}.items():
    st._config.set_option("theme." + key, value)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap');
.stApp {background: BG; color: TEXT;}
.stApp h1, .stApp h2, .stApp h3, .hero, .kpi, .result {font-family: 'Sora', sans-serif;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 3.5rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg, #16294A, #0E4A55); border-radius: 20px; padding: 28px 32px; border-bottom: 6px solid TEAL;}
.hero h1 {color: #fff; margin: 0; padding: 0; font-size: 2.1rem;}
.hero p {color: #B9D4E8; margin: 8px 0 0;}
.kpis {display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin: 16px 0;}
.kpi {background: CARD; border-radius: 14px; padding: 16px 20px; border-left: 6px solid TEAL;}
.kpi b {display: block; font-size: 1.7rem; color: TEXT;}
.kpi span {color: #93A9C2; font-size: .9rem;}
.stTabs [role="tablist"] {gap: 8px;}
.stTabs [data-testid="stTabHighlight"], .react-aria-SelectionIndicator {display: none;}
.stTabs [data-baseweb="tab-highlight"] {display: none;}
[class*="st-key-panel"] {background: CARD; border-radius: 16px; padding: 18px; border-top: 5px solid TEAL;}
.stButton button, .stDownloadButton button {border-radius: 10px; padding: .6rem 1.8rem; font-weight: 600;}
.stButton button[kind="primary"] {background: TEAL; border-color: TEAL; color: BG; width: 100%;}
.stButton button[kind="primary"]:hover {background: #5FE0E4; border-color: #5FE0E4; color: BG;}
[data-testid="stMetric"] {background: CARD; border-radius: 14px; padding: 16px 20px;}
.result {background: CARD; border-radius: 16px; padding: 20px; margin-bottom: 12px;}
.signal {display: flex; align-items: flex-end; gap: 6px; height: 90px;}
.signal i {flex: 1; border-radius: 4px; background: #263A59;}
.panel {background: CARD; border-radius: 16px; padding: 18px 20px; margin-bottom: 16px;}
.panel h4 {margin: 0 0 12px; padding: 0; font-family: 'Sora', sans-serif; color: TEXT;}
.row {display: grid; grid-template-columns: minmax(110px, 38%) 1fr 52px; gap: 10px; align-items: center; margin: 10px 0; font-size: .9rem;}
.track {background: #263A59; border-radius: 6px; height: 12px;}
.track div {height: 12px; border-radius: 6px;}
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *, [data-testid="stCheckbox"] *,
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
[data-testid="stCaptionContainer"] *, [data-testid="stSliderTickBar"] *,
[data-testid="stMetric"] *, [data-testid="stTable"] th, [data-testid="stTable"] td, .stApp h2, .stApp h3 {color: TEXT !important;}
.hero p {color: #B9D4E8 !important;}
.stTabs button[role="tab"] p, [data-testid="stTab"] p {color: TEXT !important;}
.stTabs [role="tab"] {background: CARD; border-radius: 10px; padding: 6px 18px;}
.stTabs [role="tab"][aria-selected="true"] {background: TEAL;}
.stTabs [role="tab"][aria-selected="true"] p {color: BG !important; font-weight: 600;}
[data-baseweb="select"] > div, [data-testid="stSelectbox"] div[role="group"],
[data-testid="stNumberInputContainer"], [data-testid="stNumberInput"] input, [data-testid="stNumberInput"] button,
[data-testid="stSelectbox"] input, [data-testid="stFileUploaderDropzone"] {background: #1B2D4A !important; color: TEXT !important; border-color: #33507A !important;}
[data-testid="stSelectbox"] *, [data-testid="stFileUploader"] * {color: TEXT !important;}
[data-testid="stSelectbox"] svg {fill: TEXT;}
[data-testid="stNumberInput"] input:disabled {-webkit-text-fill-color: #93A9C2;}
[data-baseweb="popover"] *, [data-testid="stSelectboxVirtualDropdown"], [role="listbox"], [role="option"] {background-color: #1B2D4A !important; color: TEXT !important;}
[role="option"]:hover, [role="option"]:hover * {background-color: #2A4570 !important;}
.stButton button, .stDownloadButton button, [data-testid="stFileUploader"] button {background: #1B2D4A !important; border: 1px solid TEAL !important;}
.stButton button p, .stDownloadButton button p {color: TEXT !important;}
.stButton button[kind="primary"] {background: TEAL !important;}
.stButton button[kind="primary"] p {color: BG !important; font-weight: 600;}
"""
for name, color in [("TEXT", TEXT), ("RED", RED), ("TEAL", TEAL), ("BG", BG), ("CARD", CARD)]:
    CSS = CSS.replace(name, color)
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(HERE / "model.pkl")


model = load_model()

info = json.loads((HERE / "metrics.json").read_text())

COLS = list(model.feature_names_in_)

CUT = info["threshold"]

NUM = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

ENC = (
    model.estimator_
    .named_steps["prep"]
    .named_transformers_["cat"]
    .named_steps["onehotencoder"]
)

CATS = [c for c in COLS if c not in NUM]

ALLOWED = {
    c: set(v)
    for c, v in zip(CATS, ENC.categories_)
}


def level(p):
    if p >= 0.6:
        return "High"
    elif p >= CUT:
        return "Medium"
    else:
        return "Low"


def prepare(d):

    x = d[COLS].copy()

    x[CATS] = x[CATS].astype(object)

    problems = []

    def rows(mask):
        return ", ".join(
            str(i + 2) for i in x.index[mask][:10]
        )

    for c in CATS:

        x[c] = x[c].mask(
            x[c].astype(str).str.strip() == ""
        )

        bad = (
            x[c].notna()
            & ~x[c].isin(ALLOWED[c])
        )

        if bad.any():
            problems.append(
                f"{c}: unexpected value on line(s) "
                f"{rows(bad)}. Allowed: "
                f"{', '.join(sorted(ALLOWED[c]))}"
            )

    blank = {}

    for k in NUM:

        blank[k] = (
            x[k].isna()
            | (x[k].astype(str).str.strip() == "")
        )

        x[k] = pd.to_numeric(
            x[k],
            errors="coerce"
        ).astype(float)

    x.loc[
        blank["TotalCharges"] & (x["tenure"] == 0),
        "TotalCharges"
    ] = 0.0

    money = lambda k: (
        np.isfinite(x[k]) & (x[k] >= 0)
    )

    rules = [
        (
            "SeniorCitizen",
            x["SeniorCitizen"].isin([0, 1]),
            "must be 0 or 1"
        ),
        (
            "tenure",
            x["tenure"].between(0, 72)
            & (x["tenure"] % 1 == 0),
            "must be a whole number from 0 to 72"
        ),
        (
            "MonthlyCharges",
            money("MonthlyCharges"),
            "must be a number, 0 or more"
        ),
        (
            "TotalCharges",
            money("TotalCharges"),
            "must be a number, 0 or more "
            "(blank only when tenure is 0)"
        )
    ]

    for k, ok, message in rules:

        if (~ok).any():
            problems.append(
                f"{k} {message} "
                f"(line(s) {rows(~ok)})."
            )

    return x, problems


def actions(r, p):

    if level(p) == "Low":
        return [
            "Keep regular service; offer loyalty rewards."
        ]

    a = []

    if r["Contract"] == "Month-to-month":
        a.append(
            "Offer a discount for a 1 or 2 year contract."
        )

    if r["tenure"] <= 12:
        a.append(
            "Schedule an onboarding check-in call."
        )

    if (
        r["InternetService"] != "No"
        and r["TechSupport"] == "No"
    ):
        a.append(
            "Offer a free tech support trial."
        )

    if r["PaymentMethod"] == "Electronic check":
        a.append(
            "Offer a small reward for automatic payment."
        )

    if r["MonthlyCharges"] >= 80:
        a.append(
            "Review the plan; consider a bill discount."
        )

    return a or [
        "Contact the customer and ask about concerns."
    ]


st.markdown(
    '<div class="hero"><h1>📡 ChurnGuard AI</h1>'
    '<p>Find the customers likely to leave, and act before they do.</p></div>',
    unsafe_allow_html=True
)

t0, t1, t2, t3, t4 = st.tabs([
    "🏠 Dashboard",
    "🔍 Predict",
    "📂 Batch CSV",
    "📊 Model performance",
    "ℹ️ About"
])


@st.cache_data
def load_data():
    return pd.read_csv(HERE / "original_dataset.csv")


def kpi_cards(items):
    return '<div class="kpis">' + "".join(
        f'<div class="kpi" style="border-color:{c}"><b>{v}</b><span>{k}</span></div>'
        for v, k, c in items
    ) + "</div>"


def rate_panel(title, rates):
    rows = ""
    for name, rate in rates.items():
        color = RED if rate >= 0.4 else AMBER if rate >= 0.2 else GREEN
        rows += (
            f'<div class="row"><span>{name}</span>'
            f'<div class="track"><div style="width:{rate:.0%};background:{color}"></div></div>'
            f'<span>{rate:.0%}</span></div>'
        )
    return f'<div class="panel"><h4>{title}</h4>{rows}</div>'


with t0:

    data = load_data()
    left = data["Churn"] == "Yes"
    lost = data.loc[left, "MonthlyCharges"].sum()

    st.markdown(
        kpi_cards([
            (f"{len(data):,}", "Total customers", TEAL),
            (f"{left.sum():,}", "Customers who left", RED),
            (f"{left.mean():.1%}", "Churn rate", AMBER),
            (f"{lost:,.0f}", "Monthly charges of leavers", RED),
        ]),
        unsafe_allow_html=True
    )

    groups = pd.cut(
        data["tenure"],
        [-1, 12, 24, 48, 72],
        labels=["0–12 months", "13–24 months", "25–48 months", "49–72 months"]
    )

    panels = [
        ("Churn rate by contract", data["Contract"]),
        ("Churn rate by internet service", data["InternetService"].replace("No", "No internet")),
        ("Churn rate by time with company", groups),
        ("Churn rate by payment method", data["PaymentMethod"]),
    ]

    for i, col in enumerate(st.columns(2)):
        for title, group in panels[i::2]:
            col.markdown(
                rate_panel(title, left.groupby(group, observed=True).mean()),
                unsafe_allow_html=True
            )


with t1:

    c1, c2, c3 = st.columns(3)

    r = {}

    yn = ["No", "Yes"]

    with c1, st.container(key="panel1"):

        st.subheader("👤 Customer")

        r["gender"] = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        r["SeniorCitizen"] = int(
            st.selectbox("Senior citizen", yn) == "Yes"
        )

        r["Partner"] = st.selectbox(
            "Partner",
            yn
        )

        r["Dependents"] = st.selectbox(
            "Dependents",
            yn
        )

        r["tenure"] = st.slider(
            "Tenure (months)",
            0,
            72,
            2
        )

    with c2, st.container(key="panel2"):

        st.subheader("🌐 Services")

        r["PhoneService"] = st.selectbox(
            "Phone service",
            ["Yes", "No"]
        )

        r["MultipleLines"] = st.selectbox(
            "Multiple lines",
            yn if r["PhoneService"] == "Yes"
            else ["No phone service"]
        )

        r["InternetService"] = st.selectbox(
            "Internet service",
            ["Fiber optic", "DSL", "No"]
        )

        for k in [
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies"
        ]:

            r[k] = st.selectbox(
                k,
                yn if r["InternetService"] != "No"
                else ["No internet service"]
            )

    with c3, st.container(key="panel3"):

        st.subheader("💳 Billing")

        r["Contract"] = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        r["PaperlessBilling"] = st.selectbox(
            "Paperless billing",
            ["Yes", "No"]
        )

        r["PaymentMethod"] = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        r["MonthlyCharges"] = st.number_input(
            "Monthly charges",
            0.0,
            200.0,
            95.0
        )

        total = float(
            r["tenure"] * r["MonthlyCharges"]
        )

        if st.checkbox(
            "Calculate total charges automatically",
            value=True,
            help=(
                "Tenure × monthly charges. "
                "This is an estimate; untick to type "
                "the billed amount."
            )
        ):

            r["TotalCharges"] = st.number_input(
                "Total charges",
                value=total,
                disabled=True
            )

        else:

            st.session_state.setdefault(
                "manual_total",
                total
            )

            r["TotalCharges"] = st.number_input(
                "Total charges",
                0.0,
                15000.0,
                key="manual_total"
            )

    if st.button(
        "Predict Churn",
        type="primary"
    ):

        x, problems = prepare(
            pd.DataFrame([r])
        )

        if problems:

            for msg in problems:

                st.error(
                    "Form input: "
                    + msg.replace(
                        " on line(s) 2",
                        ""
                    ).replace(
                        " (line(s) 2)",
                        ""
                    )
                )

        else:

            try:

                p = float(
                    model.predict_proba(x)[0, 1]
                )

                color = {"High": RED, "Medium": AMBER, "Low": GREEN}[level(p)]
                lit = max(1, round(p * 10))
                bars = "".join(
                    f'<i style="height:{(i + 1) * 10}%;'
                    f'{"background:" + color if i < lit else ""}"></i>'
                    for i in range(10)
                )
                st.markdown(
                    f'<div class="result" style="border-left:8px solid {color}">'
                    f'<div class="signal">{bars}</div></div>',
                    unsafe_allow_html=True
                )

                st.metric(
                    "Churn probability",
                    f"{p:.1%}"
                )

                risk = level(p)

                if risk == "High":
                    st.error("High risk")

                elif risk == "Medium":
                    st.warning("Medium risk")

                else:
                    st.success("Low risk")

                st.write(
                    "Likely to leave."
                    if p >= CUT
                    else "Likely to stay."
                )

                st.subheader("Recommended actions")

                for a in actions(r, p):
                    st.write("- " + a)

                st.subheader("Customer summary")

                st.write(
                    f"{r['Contract']} contract, "
                    f"{r['tenure']} months, "
                    f"{r['MonthlyCharges']:.2f} per month, "
                    f"{r['InternetService']} internet."
                )

            except Exception as e:

                st.error(
                    f"Prediction failed: {e}"
                )


with t2:

    st.download_button(
        "Download template",
        pd.DataFrame([r])[COLS].to_csv(index=False),
        "template.csv"
    )

    f = st.file_uploader(
        "Upload customers (CSV)",
        type="csv"
    )

    if f:

        try:

            try:
                d = pd.read_csv(
                    f,
                    index_col=False
                )

            except pd.errors.EmptyDataError:
                d = pd.DataFrame()

            missing = set(COLS) - set(d.columns)

            if d.empty:

                st.error(
                    "The CSV is empty. Add a header row "
                    "and at least one customer."
                )

            elif missing:

                st.error(
                    f"Missing columns: "
                    f"{', '.join(sorted(missing))}"
                )

            else:

                x, problems = prepare(d)

                if problems:

                    for msg in problems:
                        st.error(msg)

                else:

                    d["ChurnProbability"] = (
                        model.predict_proba(x)[:, 1]
                    )

                    d["Risk"] = (
                        d["ChurnProbability"].map(level)
                    )

                    d["Prediction"] = np.where(
                        d["ChurnProbability"] >= CUT,
                        "Likely to Leave",
                        "Likely to Stay"
                    )

                    st.dataframe(
                        d,
                        column_config={
                            "ChurnProbability":
                            st.column_config.NumberColumn(
                                format="percent"
                            )
                        }
                    )

                    st.bar_chart(
                        d["Risk"].value_counts(),
                        color=TEAL
                    )

                    st.download_button(
                        "Download results",
                        d.to_csv(index=False),
                        "predictions.csv"
                    )

        except Exception as e:

            st.error(
                f"Could not read this file: {e}"
            )


with t3:

    st.write(
        f"Model: **{info['winner']}**, "
        "tested on customers not used in training."
    )

    for col, (k, v) in zip(
        st.columns(5),
        info["final"].items()
    ):

        col.metric(
            "ROC-AUC" if k == "ROC_AUC" else k,
            f"{v:.3f}" if k == "ROC_AUC"
            else f"{v:.1%}"
        )

    st.table(
        pd.DataFrame(
            info["cm"],
            index=[
                "Actually stayed",
                "Actually left"
            ],
            columns=[
                "Predicted stay",
                "Predicted churn"
            ]
        )
    )


with t4:

    st.write(
        "Student project using the IBM Telco Customer "
        "Churn sample data. Use predictions to support, "
        "not replace, staff judgement. "
        f"Risk bands: Low under {CUT:.1%}, "
        f"Medium {CUT:.1%} to under 60%, "
        "High 60% or more. "
        "Medium and High are predicted as likely to leave."
    )
