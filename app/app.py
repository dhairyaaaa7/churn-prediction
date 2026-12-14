import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Churn Predictor", layout="wide")

BASE = Path(__file__).parent
model = joblib.load(BASE / "churn_model.pkl")
columns = joblib.load(BASE / "columns.pkl")

st.title("Customer Churn Predictor")
st.caption("Enter customer details to estimate the chance they will leave.")

yn = ["No", "Yes"]
svc = ["No", "Yes", "No internet service"]

c1, c2, c3, c4 = st.columns(4)

with c1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", yn)
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", yn)
    tenure = st.slider("Tenure (months)", 0, 72, 12)
with c2:
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
    security = st.selectbox("Online Security", svc)
    backup = st.selectbox("Online Backup", svc)
with c3:
    protection = st.selectbox("Device Protection", svc)
    support = st.selectbox("Tech Support", svc)
    tv = st.selectbox("Streaming TV", svc)
    movies = st.selectbox("Streaming Movies", svc)
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
with c4:
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    payment = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = st.number_input("Monthly Charges", 18.0, 120.0, 70.0)
    predict = st.button("Predict", type="primary")

total = tenure * monthly

if predict:
    row = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": multiple, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup,
        "DeviceProtection": protection, "TechSupport": support,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }])[columns]

    prob = model.predict_proba(row)[0, 1]
    r1, r2 = st.columns([1, 3])
    r1.metric("Churn probability", f"{prob:.1%}")
    if prob >= 0.5:
        r2.error("High risk: consider a retention offer.")
    else:
        r2.success("Low risk of churn.")