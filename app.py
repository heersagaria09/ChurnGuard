from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = Path(__file__).parent / "dataset" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


@st.cache_resource
def load_model():
    data = pd.read_csv(DATA_PATH)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

    features = data.drop(columns=["customerID", "Churn"])
    target = data["Churn"].map({"No": 0, "Yes": 1})
    numerical_features = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = features.select_dtypes(exclude=["number"]).columns.tolist()

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]

    return model, recall_score(y_test, predictions), roc_auc_score(y_test, probabilities)


st.set_page_config(page_title="ChurnGuard", page_icon="🛡️", layout="wide")
st.title("🛡️ ChurnGuard")
st.caption("Explore customer churn risk with the project's Logistic Regression model.")

try:
    model, validation_recall, validation_auc = load_model()
except FileNotFoundError as error:
    st.error(f"Could not find the project dataset: {error.filename}")
    st.stop()

metric_recall, metric_auc, metric_model = st.columns(3)
metric_recall.metric("Validation recall", f"{validation_recall:.1%}")
metric_auc.metric("Validation ROC-AUC", f"{validation_auc:.3f}")
metric_model.metric("Prediction model", "Logistic Regression")

st.divider()
st.subheader("Estimate churn risk")
st.write(
    "Enter a customer's service and account details. The prediction is an estimate "
    "from a model trained on the included Telco Customer Churn dataset."
)

with st.form("customer_details"):
    st.markdown("#### Customer profile")
    profile_a, profile_b, profile_c = st.columns(3)
    gender = profile_a.selectbox("Gender", ["Female", "Male"])
    senior_citizen = profile_a.selectbox("Senior citizen", ["No", "Yes"])
    partner = profile_b.selectbox("Has a partner", ["No", "Yes"])
    dependents = profile_b.selectbox("Has dependents", ["No", "Yes"])
    tenure = profile_c.number_input("Tenure (months)", min_value=0, max_value=100, value=12)

    st.markdown("#### Services")
    service_a, service_b, service_c = st.columns(3)
    phone_service = service_a.selectbox("Phone service", ["Yes", "No"])
    multiple_lines = service_a.selectbox(
        "Multiple lines", ["No", "Yes", "No phone service"]
    )
    internet_service = service_b.selectbox(
        "Internet service", ["DSL", "Fiber optic", "No"]
    )
    online_security = service_b.selectbox(
        "Online security", ["No", "Yes", "No internet service"]
    )
    online_backup = service_c.selectbox(
        "Online backup", ["No", "Yes", "No internet service"]
    )
    device_protection = service_c.selectbox(
        "Device protection", ["No", "Yes", "No internet service"]
    )
    tech_support = service_a.selectbox(
        "Tech support", ["No", "Yes", "No internet service"]
    )
    streaming_tv = service_b.selectbox(
        "Streaming TV", ["No", "Yes", "No internet service"]
    )
    streaming_movies = service_c.selectbox(
        "Streaming movies", ["No", "Yes", "No internet service"]
    )

    st.markdown("#### Account")
    account_a, account_b, account_c = st.columns(3)
    contract = account_a.selectbox(
        "Contract", ["Month-to-month", "One year", "Two year"]
    )
    paperless_billing = account_b.selectbox("Paperless billing", ["Yes", "No"])
    payment_method = account_c.selectbox(
        "Payment method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )
    monthly_charges = account_a.number_input(
        "Monthly charges ($)", min_value=0.0, max_value=500.0, value=70.0, step=1.0
    )
    total_charges = account_b.number_input(
        "Total charges ($)", min_value=0.0, max_value=100000.0, value=840.0, step=10.0
    )
    submitted = st.form_submit_button("Estimate churn risk", type="primary")

if submitted:
    customer = pd.DataFrame(
        [
            {
                "gender": gender,
                "SeniorCitizen": int(senior_citizen == "Yes"),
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
                "TotalCharges": total_charges,
            }
        ]
    )
    probability = model.predict_proba(customer)[0, 1]

    st.divider()
    result, probability_column = st.columns([2, 1])
    if probability >= 0.5:
        result.warning("The model classifies this profile as likely to churn.")
    else:
        result.success("The model classifies this profile as unlikely to churn.")
    probability_column.metric("Estimated churn probability", f"{probability:.1%}")
    st.caption(
        "This estimate is for exploration only. It is not a guarantee or a substitute "
        "for human review; model performance may differ for other customer populations."
    )
