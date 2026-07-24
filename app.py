import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import base64
import plotly.express as px
import os

# ============================================================
# Load Model
# (credit_risk_model.joblib now stores only plain numpy arrays —
#  coef, intercept, scaler_mean, scaler_scale — NOT a live sklearn
#  Pipeline/SGDClassifier object. This makes it immune to sklearn
#  version mismatches between the notebook and wherever app.py runs:
#  pickling a live sklearn estimator ties the file to that exact
#  sklearn build's internal C/Cython classes, and unpickling it on
#  a different version can fail exactly like the "Can't get
#  attribute 'Log'" error. Plain numpy arrays have no such
#  dependency.)
# ============================================================

package = joblib.load("credit_risk_model.joblib")

coef = package["coef"]
intercept = package["intercept"]
scaler_mean = package["scaler_mean"]
scaler_scale = package["scaler_scale"]
feature_names = package["feature_names"]
recovery_rate = package["recovery_rate"]
lgd = package["loss_given_default"]

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def predict_manual(X_df):
    """Reproduces pipeline.predict / predict_proba using plain numpy —
    scale, take the dot product, sigmoid, threshold at 0.5."""
    x_scaled = (X_df.values - scaler_mean) / scaler_scale
    logits = x_scaled @ coef + intercept
    p1 = sigmoid(logits)
    p0 = 1 - p1
    proba = np.column_stack([p0, p1])
    pred = (p1 >= 0.5).astype(int)
    return pred, proba

# Lightweight stand-in exposing coef_/intercept_ so shap.LinearExplainer
# can use it, without needing an actual (version-pinned) sklearn object.
class LinearModelStub:
    def __init__(self, coef, intercept):
        self.coef_ = np.array([coef])
        self.intercept_ = np.array([intercept])

sgd_model = LinearModelStub(coef, intercept)

# The SGDClassifier is linear, not tree-based, so TreeExplainer doesn't
# apply here -> use LinearExplainer instead. It operates on scaled
# features, and a zero vector in scaled space = the training feature
# means, which is a valid baseline for SHAP.
explainer = shap.LinearExplainer(
    sgd_model,
    masker=shap.maskers.Independent(np.zeros((1, len(feature_names))))
)

st.set_page_config(
    page_title="Credit Risk Predictor",
    page_icon="🏦",
    layout="wide"
)

def add_bg(image_path="loan.jpg"):
    if not os.path.exists(image_path):
        return
    with open(image_path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>

        .stApp {{

        background-image: url("data:image/jpg;base64,{data}");

        background-size: cover;

        background-position: center;

        background-attachment: fixed;

        }}

        </style>
        """,

        unsafe_allow_html=True
    )

add_bg()

st.markdown("""
<style>

[data-testid="stSidebar"]{

background:rgba(0,0,0,0.65);

}

div[data-testid="stMetric"]{

background:rgba(255,255,255,0.08);

padding:15px;

border-radius:12px;

}

</style>
""", unsafe_allow_html=True)

st.title("🏦 AI Credit Risk Assessment")

st.caption(
    "Machine Learning powered credit risk analysis using SGDClassifier"
)

with st.sidebar:

    st.title("🏦 Borrower Details")

    st.header("Borrower Information")

    credit_lines_outstanding = st.number_input(
        "Credit Lines Outstanding",
        value=4
    )

    loan_amt_outstanding = st.number_input(
        "Loan Amount Outstanding",
        value=25000.0
    )

    total_debt_outstanding = st.number_input(
        "Total Debt Outstanding",
        value=8000.0
    )

    income = st.number_input(
        "Annual Income",
        value=180000.0
    )

    years_employed = st.number_input(
        "Years Employed",
        value=5.0
    )

    fico_score = st.number_input(
        "FICO Score",
        300,
        850,
        750
    )

    predict = st.button("Predict Risk")

# ====================================================
# Prediction
# ====================================================

if predict:

    # -------------------------
    # Feature Engineering
    # -------------------------

    dti_ratio = (
        total_debt_outstanding / income
    )

    loan_to_income_ratio = (
        loan_amt_outstanding / income
    )

    debt_per_credit_line = (
        total_debt_outstanding /
        (credit_lines_outstanding + 1)
    )

    # -------------------------
    # Model Input
    # -------------------------

    prediction_df = pd.DataFrame([{
        "credit_lines_outstanding": credit_lines_outstanding,
        "loan_amt_outstanding": loan_amt_outstanding,
        "total_debt_outstanding": total_debt_outstanding,
        "income": income,
        "years_employed": years_employed,
        "fico_score": fico_score,
        "dti_ratio": dti_ratio,
        "loan_to_income_ratio": loan_to_income_ratio,
        "debt_per_credit_line": debt_per_credit_line
    }])[feature_names].astype(float)

    # -------------------------
    # Prediction
    # -------------------------
    pred_arr, proba_arr = predict_manual(prediction_df)
    prediction = pred_arr[0]
    probabilities = proba_arr[0]

    # -------------------------
    # Expected Loss
    # -------------------------
    pd_probability = probabilities[1]
    expected_loss = pd_probability * lgd * loan_amt_outstanding

    st.subheader("Why did the model make this prediction?")

    scaled_input = (prediction_df.values - scaler_mean) / scaler_scale
    shap_values = explainer.shap_values(scaled_input)

    # -------------------------
    # Display Result
    # -------------------------

    st.divider()

    confidence = max(probabilities)

    st.header("Credit Risk Assessment")

    if prediction == 0:

        st.success("🟢 LOW RISK")

    else:

        st.error("🔴 HIGH RISK")

    m1, m2 = st.columns(2)

    with m1:
        st.metric(
            "Model Confidence",
            f"{confidence:.2%}"
        )

    with m2:
        st.metric(
            "Expected Loss",
            f"₹{expected_loss:,.2f}"
        )

# -------------------------
# Confidence
# -------------------------

    st.subheader("Prediction Confidence")

    prob_df = pd.DataFrame({
        "Risk": ["Low Risk", "High Risk"],
        "Probability": [
            probabilities[0] * 100,
            probabilities[1] * 100
        ]
    })

    fig = px.bar(
        prob_df,
        x="Probability",
        y="Risk",
        orientation="h",
        text="Probability",
        color="Risk"
    )

    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")

    fig.update_layout(
        xaxis_title="Confidence (%)",
        yaxis_title="",
        showlegend=False,
        height=300
    )

    st.plotly_chart(fig, use_container_width=True)

    if isinstance(shap_values, list):
        shap_to_plot = shap_values[1]
    else:
        shap_to_plot = shap_values

    fig, ax = plt.subplots(figsize=(8,5))

    shap.plots.waterfall(
        shap.Explanation(
            values=shap_to_plot[0],
            base_values=explainer.expected_value,
            data=prediction_df.iloc[0],
            feature_names=prediction_df.columns
        ),
        show=False
    )

    st.pyplot(fig)

    # -------------------------
    # Lending Recommendation
    # -------------------------

    st.subheader("Recommendation")

    if prediction == 0:

        st.success(
            "✅ Loan can be approved."
        )

    else:

        st.error(
            "❌ Reject loan or request additional collateral."
        )

    # -------------------------------
    # Borrower's Info
    # -------------------------------

    st.subheader("Borrower Summary")

    c1, c2 = st.columns(2)

    with c1:

        st.metric("Income", f"₹{income:,.0f}")

        st.metric("Loan Amount Outstanding", f"₹{loan_amt_outstanding:,.0f}")

        st.metric("FICO Score", fico_score)

    with c2:

        st.metric("Credit Lines Outstanding", credit_lines_outstanding)

        st.metric("Total Debt Outstanding", f"₹{total_debt_outstanding:,.0f}")

        st.metric("Years Employed", years_employed)

    # -------------------------
    # Show Model Features
    # -------------------------

    with st.expander("View Engineered Features"):
        st.dataframe(prediction_df)
