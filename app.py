"""
Customer Churn Prediction App

A Streamlit application for predicting customer churn
using a trained Logistic Regression model.
"""

import json

import joblib
import pandas as pd
import streamlit as st


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# Load Model Metrics
# ============================================================

with open("models/metrics.json", "r") as file:
    metrics = json.load(file)

pipeline = joblib.load("models/churn_pipeline.pkl")

# ============================================================
# Main Page
# ============================================================

st.title("📊 Customer Churn Prediction")

st.markdown(
    """
Predict whether a telecom customer is likely to churn using a trained
Machine Learning model.
"""
)

st.divider()

# ============================================================
# Customer Profile
# ============================================================

st.subheader("👤 Customer Profile")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    partner = st.selectbox(
        "Partner",
        ["Yes", "No"]
    )

with col2:
    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1]
    )

    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )

# ============================================================
# Services
# ============================================================

st.subheader("📡 Services")

col1, col2 = st.columns(2)

with col1:

    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    device_protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

with col2:

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )

# ============================================================
# Billing Information
# ============================================================

st.subheader("💳 Billing Information")

col1, col2 = st.columns(2)

with col1:

    contract = st.selectbox(
        "Contract",
        [
            "Month-to-month",
            "One year",
            "Two year"
        ]
    )

    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=72,
        value=12
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

with col2:

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=840.0
    )

st.divider()

if st.button("🔮 Predict Churn", use_container_width=True):

    customer_data = pd.DataFrame(
    {
        "gender": [gender],
        "SeniorCitizen": [senior_citizen],
        "Partner": [partner],
        "Dependents": [dependents],
        "tenure": [tenure],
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
        "PaperlessBilling": ["Yes"],
        "PaymentMethod": [payment_method],
        "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges]
    }
)

# ============================================================
# Make Prediction
# ============================================================

prediction = pipeline.predict(customer_data)[0]
probability = pipeline.predict_proba(customer_data)[0]

stay_probability = probability[0]
churn_probability = probability[1]

st.divider()

st.subheader("📊 Prediction Result")

# ------------------------------------------------------------
# Prediction Banner
# ------------------------------------------------------------

if prediction == "Yes":
    st.error("🔴 Customer is likely to Churn")
else:
    st.success("🟢 Customer is likely to Stay")

# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Stay Probability",
        f"{stay_probability:.2%}"
    )

with col2:
    st.metric(
        "Churn Probability",
        f"{churn_probability:.2%}"
    )

with col3:

    if churn_probability < 0.30:
        risk = "🟢 Low"

    elif churn_probability < 0.70:
        risk = "🟡 Medium"

    else:
        risk = "🔴 High"

    st.metric(
        "Risk Level",
        risk
    )

# ------------------------------------------------------------
# Progress Bar
# ------------------------------------------------------------

st.write("### Churn Probability")

st.progress(float(churn_probability))

st.divider()

st.subheader("💡 Recommendation")

if churn_probability < 0.30:

    st.success(
        """
This customer has a **low risk of churning**.

Continue providing the current level of service and monitor future behaviour.
"""
    )

elif churn_probability < 0.70:

    st.warning(
        """
This customer has a **medium risk of churning**.

Consider offering loyalty incentives, promotional discounts,
or proactive customer engagement.
"""
    )

else:

    st.error(
        """
This customer has a **high risk of churning**.

Immediate retention actions are recommended, including:

• Personal follow-up

• Special retention offer

• Contract upgrade

• Priority customer support
"""
    )

# ============================================================
# Sidebar
# ============================================================

with st.sidebar:

    st.header("📁 Project Information")

    st.write(
        """
        **Project**

        Customer Churn Prediction

        **Algorithm**

        Logistic Regression
        """
    )

    st.divider()

    st.header("📈 Model Performance")

    st.metric(
        "Accuracy",
        f"{metrics['accuracy']:.2%}"
    )

    st.metric(
        "Precision",
        f"{metrics['precision']:.2%}"
    )

    st.metric(
        "Recall",
        f"{metrics['recall']:.2%}"
    )

    st.metric(
        "F1 Score",
        f"{metrics['f1_score']:.2%}"
    )

    st.metric(
        "ROC-AUC",
        f"{metrics['roc_auc']:.2%}"
    )

    st.divider()

    st.info(
        "This application predicts whether a telecom customer "
        "is likely to churn based on demographic, service, and "
        "billing information."
    )

# ============================================================
# Footer
# ============================================================

st.divider()

st.markdown("### 📌 Project Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        """
**Developed By**

Faizan Masood

**Version**

1.0.0
"""
    )

with col2:
    st.markdown(
        f"""
**Machine Learning Model**

{metrics["model"]}

**Accuracy**

{metrics["accuracy"]:.2%}
"""
    )

with col3:
    st.markdown(
        """
**Dataset**

IBM Telco Customer Churn

**Framework**

Streamlit + Scikit-learn
"""
    )

st.divider()

st.caption(
    "© 2026 Faizan Masood | Customer Churn Prediction System | End-to-End Machine Learning Project"
)