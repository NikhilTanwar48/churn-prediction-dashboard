import streamlit as st
import pandas as pd
import joblib
import os

# -------------------------------
# Page config
# -------------------------------
st.set_page_config(page_title="Customer Churn Dashboard", page_icon="📊", layout="wide")

# Custom CSS for styling
st.markdown("""
    <style>
    .metric-container {
        background: #f8f9fa;
        padding: 15px;
        border-radius: 12px;
        box-shadow: 0px 1px 3px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# -------------------------------
# Load pipeline
# -------------------------------
pipeline_file = None
for f in os.listdir("results"):
    if f.endswith("_pipeline.pkl"):
        pipeline_file = os.path.join("results", f)
        break

if pipeline_file is None:
    st.error("❌ No trained pipeline found. Run `python train_model.py` first.")
    st.stop()

pipe = joblib.load(pipeline_file)

# -------------------------------
# Sidebar
# -------------------------------
st.sidebar.title("⚙️ About This App")
st.sidebar.info("""
This dashboard predicts **customer churn** using ML models trained on the **Telco dataset**.

- Models tested: Logistic Regression, Random Forest, XGBoost  
- Best pipeline automatically selected  
- Built with Python + Streamlit  
""")

st.sidebar.markdown("📂 [View GitHub Project](https://github.com/NikhilTanwar48)")

# -------------------------------
# Dashboard title
# -------------------------------
st.title("📊 Customer Churn Prediction Dashboard")
st.markdown("Easily predict if a customer will churn based on their profile, services, and billing information.")

# -------------------------------
# Show KPIs
# -------------------------------
if os.path.exists("results/summary.csv"):
    summary = pd.read_csv("results/summary.csv")
    st.subheader("📌 Key Metrics")

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"<div class='metric-container'><h3>{int(summary['Total Customers'].iloc[0])}</h3><p>Total Customers</p></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='metric-container'><h3>{int(summary['Churned'].iloc[0])}</h3><p>Churned</p></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='metric-container'><h3>{int(summary['Active'].iloc[0])}</h3><p>Active</p></div>", unsafe_allow_html=True)
    c4.markdown(f"<div class='metric-container'><h3>{float(summary['Churn Rate (%)'].iloc[0])}%</h3><p>Churn Rate</p></div>", unsafe_allow_html=True)

# -------------------------------
# Input form
# -------------------------------
st.markdown("---")
st.subheader("🔮 Predict Customer Churn")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    phone_service = st.selectbox("Phone Service", ["No", "Yes"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])

with col2:
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
    payment_method = st.selectbox("Payment Method", [
        "Electronic check", 
        "Mailed check", 
        "Bank transfer (automatic)", 
        "Credit card (automatic)"
    ])
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=1000.0)

submitted = st.button("🚀 Predict Now")

# -------------------------------
# Prediction
# -------------------------------
if submitted:
    user = pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [1 if senior_citizen == "Yes" else 0],
        "Partner": [partner],
        "Dependents": [dependents],
        "PhoneService": [phone_service],
        "MultipleLines": [multiple_lines],
        "InternetService": [internet_service],
        "OnlineSecurity": [online_security],
        "OnlineBackup": [online_backup],
        "DeviceProtection": [device_protection],
        "TechSupport": [tech_support],
        "StreamingTV": [streaming_tv],
        "StreamingMovies": [streaming_movies],
        "Contract": [contract],
        "PaperlessBilling": [paperless_billing],
        "PaymentMethod": [payment_method],
        "tenure": [tenure],
        "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges]
    })

    proba = pipe.predict_proba(user)[0][1]
    pred = 1 if proba >= 0.5 else 0

    st.markdown("---")
    if pred == 1:
        st.error(f"⚠️ Customer likely to **CHURN** (Probability: {proba:.2f})")
    else:
        st.success(f"✅ Customer likely to **STAY** (Probability: {proba:.2f})")
