import streamlit as st
import joblib
import os
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# Sidebar
with st.sidebar:
    st.title("📊 Churn Predictor")

    st.write("Machine Learning Based Customer Analysis")

    st.divider()

    st.subheader("About the Project")

    st.write(
        "This application uses a Logistic Regression "
        "model trained on the IBM Telco Customer Churn dataset."
    )

    st.divider()

    st.subheader("Model Information")

    st.write("**Algorithm:** Logistic Regression")
    st.write("**Decision Threshold:** 35%")
    st.write("**Dataset Size:** 7,043 customers")

    st.divider()

    st.caption("Developed as a Machine Learning project.")


# Application title
st.title("Customer Churn Predictor")

st.write(
    "Predict whether a telecom customer is likely to leave "
    "the service using a Machine Learning model."
)

st.divider()

st.subheader("Customer Churn Prediction")

st.info(
    "Enter customer details to generate a churn prediction."
)


# Load trained model
MODEL_PATH = os.path.join("models", "churn_model.pkl")

try:
    model_artifact = joblib.load(MODEL_PATH)

    model = model_artifact["model"]
    threshold = model_artifact["threshold"]

    st.success("Machine Learning model loaded successfully!")

except FileNotFoundError:
    st.error("Model file not found. Check the models folder.")
    st.stop()


# Add customer information inputs
st.subheader("1. Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Has Partner?", ["Yes", "No"])
    dependents = st.selectbox("Has Dependents?", ["Yes", "No"])

with col2:
    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=72,
        value=12
    )
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )

with col3:
    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )
    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )
    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

# Additional services inputs
st.divider()

st.subheader("2. Additional Services")

col1, col2, col3 = st.columns(3)

with col1:
    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

    device_protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

with col2:
    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )

with col3:
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        max_value=200.0,
        value=70.0,
        step=1.0
    )

    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        value=840.0,
        step=10.0
    )



# Prediction button and logic
st.divider()

if st.button("Predict Customer Churn", type="primary"):
    
    if tenure == 0 and total_charges > 0:
        st.warning(
            "A customer with 0 months of tenure should have "
            "Total Charges equal to 0."
        )
        st.stop()

    input_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])

    probabilities = model.predict_proba(input_data)

    yes_index = list(model.classes_).index("Yes")
    churn_probability = probabilities[0][yes_index]

    prediction = (
        "Yes" if churn_probability >= threshold else "No"
    )
    
    # Store prediction in session history
    st.session_state.prediction_history.append({
        "Tenure (Months)": tenure,
        "Contract": contract,
        "Monthly Charges": monthly_charges,
        "Churn Probability (%)": round(
            churn_probability * 100, 2
        ),
        "Prediction": (
            "High Risk" if prediction == "Yes" else "Low Risk"
        )
    })


    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Decision Threshold",
            f"{threshold * 100:.0f}%"
        )

    st.progress(float(churn_probability))

    if prediction == "Yes":
        st.error("⚠️ High Churn Risk — Customer Likely to Leave")
    else:
        st.success("✅ Low Churn Risk — Customer Likely to Stay")

    if churn_probability >= threshold:
        st.write(
            "The model estimates that this customer has a higher "
            "risk of leaving the telecom service."
        )
    else:
        st.write(
            "The model estimates that this customer has a lower "
            "risk of leaving the telecom service."
        )

    st.caption(
        "This prediction is based on learned patterns in historical "
        "customer data and is not a guarantee of future behavior."
    )

# Display prediction history
st.divider()

st.subheader("Prediction History")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    if st.button("Clear Prediction History"):
        st.session_state.prediction_history = []
        st.rerun()

else:
    st.info("No predictions generated yet.")


st.divider()

st.subheader("About This Project")

st.write("""
The Customer Churn Predictor is a Machine Learning application
designed to estimate the likelihood of telecom customers leaving
their service provider.

**Dataset:** IBM Telco Customer Churn

**Dataset Size:** 7,043 customer records

**Selected Algorithm:** Logistic Regression

**Preprocessing:** StandardScaler and OneHotEncoder

**Decision Threshold:** 0.35

**Evaluation Metrics:**
- Accuracy: 76.44%
- Precision: 54.32%
- Recall: 70.59%
- F1 Score: 61.40%
- ROC-AUC: 84.21%
""")

st.caption(
    "Academic Machine Learning Project | BE Robotics and Automation"
)
