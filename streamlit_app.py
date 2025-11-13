# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

MODEL_PATH = "model_pipeline.joblib"

st.set_page_config(page_title="Financial Inclusion - Bank Account Predictor", layout="centered")

st.title("Financial Inclusion — Bank Account Predictor")
st.write("""
Enter an individual's demographic features and the model will predict whether they are likely to have a bank account.
""")

# Load model
@st.cache_resource
def load_model(path=MODEL_PATH):
    if not os.path.exists(path):
        st.error(f"Model file not found at `{path}`. Run training script first (train_model.py).")
        return None
    pipeline = joblib.load(path)
    return pipeline

pipeline = load_model()
if pipeline is None:
    st.stop()

# To build the input form, get the original dataset columns (for friendly options and defaults)
DEFAULT_CSV = "Financial_inclusion_dataset.csv"
if os.path.exists(DEFAULT_CSV):
    df_defaults = pd.read_csv(DEFAULT_CSV)
else:
    # Minimal defaults if CSV not present
    df_defaults = pd.DataFrame({
        "country": ["Kenya", "Tanzania", "Uganda", "Burundi"],
        "year": [2018],
        "location_type": ["Urban", "Rural"],
        "cellphone_access": ["Yes","No"],
        "household_size": [3],
        "age_of_respondent": [30],
        "gender_of_respondent": ["Male", "Female"],
        "relationship_with_head": ["Head of Household","Spouse","Other"],
        "marital_status": ["Married","Single","Divorced"],
        "education_level": ["No education","Primary","Secondary","Tertiary"],
        "job_type": ["Self employed","Formally employed","Informally employed","Unemployed"]
    })

# Build the form
with st.form("input_form"):
    st.subheader("Individual features")

    country = st.selectbox("Country", options=sorted(df_defaults["country"].unique().tolist()))
    year = st.number_input("Survey year", min_value=1990, max_value=2100, value=int(df_defaults["year"].iat[0] if "year" in df_defaults.columns else 2018))
    location_type = st.selectbox("Location type", options=sorted(df_defaults["location_type"].unique().tolist()))
    cellphone_access = st.selectbox("Has cellphone access?", options=sorted(df_defaults["cellphone_access"].unique().tolist()))
    household_size = st.number_input("Household size", min_value=1, max_value=50, value=int(df_defaults["household_size"].iat[0] if "household_size" in df_defaults.columns else 3))
    age_of_respondent = st.number_input("Age of respondent", min_value=10, max_value=120, value=int(df_defaults["age_of_respondent"].iat[0] if "age_of_respondent" in df_defaults.columns else 30))
    gender_of_respondent = st.selectbox("Gender", options=sorted(df_defaults["gender_of_respondent"].unique().tolist()))
    relationship_with_head = st.selectbox("Relationship with household head", options=sorted(df_defaults["relationship_with_head"].unique().tolist()))
    marital_status = st.selectbox("Marital status", options=sorted(df_defaults["marital_status"].unique().tolist()))
    education_level = st.selectbox("Education level", options=sorted(df_defaults["education_level"].unique().tolist()))
    job_type = st.selectbox("Job type", options=sorted(df_defaults["job_type"].unique().tolist()))

    submitted = st.form_submit_button("Predict")

if submitted:
    # Create single-row DataFrame matching training columns order
    input_dict = {
        "country": country,
        "year": int(year),
        "location_type": location_type,
        "cellphone_access": cellphone_access,
        "household_size": int(household_size),
        "age_of_respondent": int(age_of_respondent),
        "gender_of_respondent": gender_of_respondent,
        "relationship_with_head": relationship_with_head,
        "marital_status": marital_status,
        "education_level": education_level,
        "job_type": job_type
    }
    X_input = pd.DataFrame([input_dict])

    # Ensure the same column order as during training
    try:
        preds_proba = pipeline.predict_proba(X_input)[:, 1]
        preds = pipeline.predict(X_input)
        proba = float(preds_proba[0])
        label = int(preds[0])
        human_label = "Yes" if label == 1 else "No"

        st.markdown("### Prediction")
        st.write(f"**Has bank account?** — **{human_label}**")
        st.write(f"**Probability (model):** {proba:.3f}")

        # Interpretation: add a simple threshold note
        st.info("Probability closer to 1 means higher likelihood of having a bank account. Use 0.5 as a default threshold, or tune depending on performance.")
    except Exception as e:
        st.error(f"Prediction failed. Error: {e}")
