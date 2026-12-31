import streamlit as st
import joblib
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

# Custom Dashboard Styling
st.markdown("""
<style>
    /* Main application background */
    .stApp {
        background-color: var(--background-color);
        color: var(--text-color);
    }

    /* Main content spacing */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Headings */
    h1, h2, h3 {
        color: var(--text-color) !important;
        font-weight: 700;
    }

    /* General text */
    p, label, .stMarkdown {
        color: var(--text-color);
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.25);
        padding: 18px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
    }

    /* Metric labels and values */
    div[data-testid="stMetric"] label,
    div[data-testid="stMetricValue"] {
        color: var(--text-color) !important;
    }

    /* Buttons */
    div.stButton > button {
        border-radius: 8px;
        font-weight: 600;
        min-height: 42px;
        transition: all 0.2s ease;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: var(--secondary-background-color);
    }

    /* Input fields */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        border-radius: 8px;
    }

    /* Divider */
    hr {
        border-color: rgba(128, 128, 128, 0.3);
    }
</style>
""", unsafe_allow_html=True)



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


# Load model evaluation results
EVALUATION_PATH = os.path.join(
    "models", "model_evaluation.pkl"
)

try:
    evaluation_artifact = joblib.load(EVALUATION_PATH)

    evaluation_metrics = evaluation_artifact["metrics"]
    confusion_mat = evaluation_artifact["confusion_matrix"]
    fpr = evaluation_artifact["fpr"]
    tpr = evaluation_artifact["tpr"]

    st.success("Model evaluation results loaded successfully!")

except FileNotFoundError:
    st.error("Model evaluation file not found.")
    st.stop()


# Model Performance Dashboard
st.divider()

st.header("Model Performance Dashboard")
st.caption(
    "Evaluation results based on the held-out test dataset "
    "using the selected 0.35 decision threshold."
)

# Evaluation metrics
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric(
        "Accuracy",
        f"{evaluation_metrics['accuracy'] * 100:.2f}%"
    )

with col2:
    st.metric(
        "Precision",
        f"{evaluation_metrics['precision'] * 100:.2f}%"
    )

with col3:
    st.metric(
        "Recall",
        f"{evaluation_metrics['recall'] * 100:.2f}%"
    )

with col4:
    st.metric(
        "F1 Score",
        f"{evaluation_metrics['f1_score'] * 100:.2f}%"
    )

with col5:
    st.metric(
        "ROC-AUC",
        f"{evaluation_metrics['roc_auc'] * 100:.2f}%"
    )

st.divider()

# Confusion Matrix and ROC Curve
chart_col1, chart_col2 = st.columns(2)

# Detect active Streamlit theme
active_theme = st.context.theme

is_dark = active_theme.get("base") == "dark"

chart_text_color = "#40FF00" if is_dark else "#2EF8FF"
chart_grid_color = "#FF0000" if is_dark else "#2BFF00"


# Confusion Matrix
with chart_col1:

    st.subheader("Confusion Matrix")
    st.caption("Actual customer status vs predicted status.")

    fig_cm, ax_cm = plt.subplots(figsize=(6, 4))

    sns.heatmap(
        confusion_mat,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
        annot_kws={
            "size": 14,
            "color": "#000000"
        },
        ax=ax_cm
    )

    ax_cm.set_xlabel(
        "Predicted",
        fontsize=11,
        color=chart_text_color
    )

    ax_cm.set_ylabel(
        "Actual",
        fontsize=11,
        color=chart_text_color
    )

    ax_cm.set_title(
        "Customer Churn Classification",
        fontsize=12,
        color=chart_text_color
    )

    ax_cm.tick_params(
        axis="both",
        colors=chart_text_color
    )

    fig_cm.patch.set_alpha(0)
    ax_cm.set_facecolor("none")

    st.pyplot(fig_cm, use_container_width=True)
    plt.close(fig_cm)


# ROC Curve
with chart_col2:

    st.subheader("ROC Curve")
    st.caption("Model's ability to distinguish churners from non-churners.")

    fig_roc, ax_roc = plt.subplots(figsize=(6, 4))

    ax_roc.plot(
        fpr,
        tpr,
        label=f"Logistic Regression (AUC = {evaluation_metrics['roc_auc']:.3f})",
        linewidth=2
    )

    ax_roc.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax_roc.set_xlabel(
        "False Positive Rate",
        color=chart_text_color
    )

    ax_roc.set_ylabel(
        "True Positive Rate",
        color=chart_text_color
    )

    ax_roc.set_title(
        "Receiver Operating Characteristic",
        color=chart_text_color
    )

    ax_roc.tick_params(
        axis="both",
        colors=chart_text_color
    )

    ax_roc.legend(
        loc="lower right",
        labelcolor=chart_text_color,
        facecolor="none",
        edgecolor=chart_grid_color
    )

    ax_roc.grid(
        alpha=0.2,
        color=chart_grid_color
    )

    fig_roc.patch.set_alpha(0)
    ax_roc.set_facecolor("none")

    st.pyplot(fig_roc, use_container_width=True)
    plt.close(fig_roc)

# Confusion Matrix Interpretation

st.subheader("Confusion Matrix Interpretation")

tn, fp, fn, tp = confusion_mat.ravel()

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("True Negatives", tn)

with col2:
    st.metric("False Positives", fp)

with col3:
    st.metric("False Negatives", fn)

with col4:
    st.metric("True Positives", tp)

st.info(
    f"The model correctly identified {tp} customers who will churn "
    f"and missed {fn} actual churners. "
    f"It also generated {fp} false churn predictions."
)

# 1. Personal Information
st.subheader("1. Personal Information")
st.caption("Basic details about the customer.")

with st.container(border=True):
    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior_citizen = st.selectbox("Senior Citizen", [0, 1])

    with col2:
        partner = st.selectbox("Has Partner?", ["Yes", "No"])
        dependents = st.selectbox("Has Dependents?", ["Yes", "No"])

    with col3:
        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12
        )


# 2. Services and Subscriptions
st.divider()
st.subheader("2. Services & Subscriptions")
st.caption("Phone, internet, contract and additional services.")

with st.container(border=True):
    col1, col2, col3 = st.columns(3)

    with col1:
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

    with col2:
        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

    with col3:
        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )


# 3. Billing Information
st.divider()
st.subheader("3. Billing Information")
st.caption("Payment method and customer charges.")

with st.container(border=True):
    col1, col2, col3 = st.columns(3)

    with col1:
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    with col2:
        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=200.0,
            value=70.0,
            step=1.0
        )

    with col3:
        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            value=840.0,
            step=10.0
        )



# Prediction Button and Logic
st.divider()

if st.button("Predict Customer Churn", type="primary", use_container_width=True):

    # Input validation
    if tenure == 0 and total_charges > 0:
        st.warning(
            "A customer with 0 months of tenure should have "
            "Total Charges equal to 0."
        )
        st.stop()

    # Prepare customer input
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

    # Generate prediction
    probabilities = model.predict_proba(input_data)

    yes_index = list(model.classes_).index("Yes")
    churn_probability = probabilities[0][yes_index]

    prediction = (
        "Yes" if churn_probability >= threshold else "No"
    )

    risk_level = (
        "High Risk" if prediction == "Yes" else "Low Risk"
    )

    # Store prediction in session history
    st.session_state.prediction_history.append({
        "Tenure (Months)": tenure,
        "Contract": contract,
        "Monthly Charges": monthly_charges,
        "Churn Probability (%)": round(
            churn_probability * 100, 2
        ),
        "Prediction": risk_level
    })

    # Prediction Results Dashboard
    st.divider()
    st.subheader("Prediction Results")
    st.caption("Machine Learning assessment of the selected customer.")

    with st.container(border=True):

        # Main metrics
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Churn Probability",
                f"{churn_probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Risk Classification",
                risk_level
            )

        with col3:
            st.metric(
                "Decision Threshold",
                f"{threshold * 100:.0f}%"
            )

        st.divider()

        # Probability visualization
        st.markdown("**Customer Churn Probability**")

        st.progress(float(churn_probability))

        st.caption(
            f"Estimated probability: "
            f"{churn_probability * 100:.2f}%"
        )

        # Risk interpretation
        if prediction == "Yes":

            st.error(
                "⚠️ High Churn Risk — Customer Likely to Leave"
            )

            st.write(
                "The estimated churn probability is equal to or "
                "above the decision threshold. This customer is "
                "classified as high risk."
            )

        else:

            st.success(
                "✅ Low Churn Risk — Customer Likely to Stay"
            )

            st.write(
                "The estimated churn probability is below the "
                "decision threshold. This customer is classified "
                "as low risk."
            )

        st.caption(
            "This prediction is based on patterns learned from "
            "historical customer data. It is an estimate, not a "
            "guarantee of future customer behavior."
        )


# Prediction History Dashboard
st.divider()
st.subheader("Prediction History")
st.caption("Review previously generated customer predictions.")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    # Calculate summary statistics
    total_predictions = len(history_df)

    high_risk_count = (
        history_df["Prediction"] == "High Risk"
    ).sum()

    low_risk_count = (
        history_df["Prediction"] == "Low Risk"
    ).sum()

    average_probability = history_df[
        "Churn Probability (%)"
    ].mean()

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Predictions", total_predictions)

    with col2:
        st.metric("High Risk", int(high_risk_count))

    with col3:
        st.metric("Low Risk", int(low_risk_count))

    with col4:
        st.metric(
            "Average Churn Probability",
            f"{average_probability:.2f}%"
        )

    st.divider()

    # Prediction history table
    st.markdown("**Customer Prediction Records**")

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    # Clear history
    if st.button("Clear Prediction History"):
        st.session_state.prediction_history = []
        st.rerun()

else:
    st.info(
        "No predictions generated yet. "
        "Generate a customer prediction to see the history."
    )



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
