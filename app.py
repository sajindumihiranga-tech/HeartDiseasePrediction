"""
Heart Disease Prediction — Streamlit App
Loads a pre-trained pipeline (scaler + classifier) and serves predictions.
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "heart_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "models", "feature_names.pkl")
MODEL_NAME_PATH = os.path.join(BASE_DIR, "models", "model_name.pkl")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_names = joblib.load(FEATURES_PATH)
    model_name = joblib.load(MODEL_NAME_PATH) if os.path.exists(MODEL_NAME_PATH) else "Classifier"
    return model, scaler, feature_names, model_name


model, scaler, feature_names, model_name = load_artifacts()

CP_LABELS = {0: "Typical angina", 1: "Atypical angina", 2: "Non-anginal pain", 3: "Asymptomatic"}
RESTECG_LABELS = {0: "Normal", 1: "ST-T abnormality", 2: "Left ventricular hypertrophy"}
SLOPE_LABELS = {0: "Upsloping", 1: "Flat", 2: "Downsloping"}
THAL_LABELS = {1: "Normal", 2: "Fixed defect", 3: "Reversible defect"}


def engineer_features(raw: dict) -> pd.DataFrame:
    """Recreate the same feature engineering used during training."""
    df = pd.DataFrame([raw])
    df["age_group"] = pd.cut(df["age"], bins=[0, 40, 55, 100], labels=[0, 1, 2]).astype(int)
    df["chol_hdl_risk"] = (df["chol"] > 240).astype(int)
    return df[feature_names]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("❤️ Heart Disease Predictor")
    st.markdown("---")
    st.subheader("Model Information")
    st.write(f"**Active model:** {model_name}")
    st.write("**Features used:**", len(feature_names))
    st.markdown("---")
    st.subheader("About")
    st.info(
        "This tool estimates heart disease risk from clinical measurements "
        "using a machine learning model trained on the UCI Heart Disease dataset. "
        "It is for educational purposes only and is not a medical diagnosis."
    )

# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------
st.title("Heart Disease Risk Prediction")
st.caption("Enter patient measurements below to estimate heart disease risk.")

tab_predict, tab_about = st.tabs(["🔍 Prediction", "📊 Model Details"])

with tab_predict:
    with st.form("patient_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Age", min_value=1, max_value=120, value=50)
            sex = st.selectbox("Sex", options=[1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
            cp = st.selectbox("Chest Pain Type", options=list(CP_LABELS.keys()), format_func=lambda x: CP_LABELS[x])
            trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=60, max_value=250, value=120)
            chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)

        with col2:
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            restecg = st.selectbox("Resting ECG", options=list(RESTECG_LABELS.keys()), format_func=lambda x: RESTECG_LABELS[x])
            thalach = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=250, value=150)
            exang = st.selectbox("Exercise-Induced Angina", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)

        with col3:
            slope = st.selectbox("Slope of Peak Exercise ST", options=list(SLOPE_LABELS.keys()), format_func=lambda x: SLOPE_LABELS[x])
            ca = st.selectbox("Number of Major Vessels (0-3)", options=[0, 1, 2, 3])
            thal = st.selectbox("Thalassemia", options=list(THAL_LABELS.keys()), format_func=lambda x: THAL_LABELS[x])

        submitted = st.form_submit_button("Predict", use_container_width=True, type="primary")

    if submitted:
        raw_input = {
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
            "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
            "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
        }

        X_input = engineer_features(raw_input)
        X_scaled = scaler.transform(X_input)

        prediction = model.predict(X_scaled)[0]
        proba = model.predict_proba(X_scaled)[0]
        confidence = proba[prediction] * 100

        st.markdown("---")
        result_col, gauge_col = st.columns([2, 1])

        with result_col:
            if prediction == 1:
                st.error("### ⚠️ High Risk of Heart Disease")
            else:
                st.success("### ✅ Low Risk of Heart Disease")
            st.metric("Model Confidence", f"{confidence:.1f}%")
            st.progress(int(confidence))

        with gauge_col:
            st.write("**Class Probabilities**")
            st.write(f"No Disease: {proba[0]*100:.1f}%")
            st.write(f"Disease: {proba[1]*100:.1f}%")

        with st.expander("View input summary"):
            st.dataframe(X_input, use_container_width=True)

with tab_about:
    st.subheader("Model Comparison Results")
    comparison_path = os.path.join(BASE_DIR, "report_assets", "model_comparison.csv")
    if os.path.exists(comparison_path):
        comp_df = pd.read_csv(comparison_path)
        st.dataframe(comp_df, use_container_width=True)
    else:
        st.warning("Model comparison file not found.")

    st.subheader("Feature Importance")
    fi_path = os.path.join(BASE_DIR, "images", "feature_importance.png")
    if os.path.exists(fi_path):
        st.image(fi_path, use_container_width=True)

    st.subheader("ROC Curves")
    roc_path = os.path.join(BASE_DIR, "images", "roc_curves.png")
    if os.path.exists(roc_path):
        st.image(roc_path, use_container_width=True)
