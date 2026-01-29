import streamlit as st
import numpy as np
import joblib

st.set_page_config(page_title="Anemia DSS", page_icon="🩸", layout="wide")

# Load model + scaler
model = joblib.load("rf_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Anemia Risk Predictor 🩸")
st.subheader("Enter Patient Information")

# Prefill using session_state if available
age = st.text_input("Age (years)", value=str(st.session_state.get("age", "")))
gender_default = st.session_state.get("gender", "Select")
gender = st.selectbox("Gender", ["Select", "Female", "Male"], 
                      index=["Select", "Female", "Male"].index(gender_default))

hb = st.text_input("Hemoglobin (g/dL)", value=str(st.session_state.get("hb", "")))
rbc = st.text_input("RBC (10⁶/μL)", value=str(st.session_state.get("rbc", "")))
pcv = st.text_input("PCV (%)", value=str(st.session_state.get("pcv", "")))
mcv = st.text_input("MCV (fL)", value=str(st.session_state.get("mcv", "")))
mch = st.text_input("MCH (pg)", value=str(st.session_state.get("mch", "")))
mchc = st.text_input("MCHC (g/dL)", value=str(st.session_state.get("mchc", "")))

if st.button("Next ➜"):
    # Validate
    if (not age or not hb or not rbc or not pcv or not mcv or not mch or not mchc or gender == "Select"):
        st.error("⚠ Please fill all fields!")
    else:
        # Store all values in session_state
        st.session_state.age = float(age)
        st.session_state.gender = gender
        st.session_state.hb = float(hb)
        st.session_state.rbc = float(rbc)
        st.session_state.pcv = float(pcv)
        st.session_state.mcv = float(mcv)
        st.session_state.mch = float(mch)
        st.session_state.mchc = float(mchc)

        # Prepare input for prediction
        gender_num = 1 if gender == "Female" else 0
        features = np.array([[gender_num, float(age), float(hb), float(rbc),
                              float(pcv), float(mcv), float(mch), float(mchc)]])

        st.session_state.pred_input = scaler.transform(features)

        # Move to result page
        st.switch_page("pages/Result.py")
