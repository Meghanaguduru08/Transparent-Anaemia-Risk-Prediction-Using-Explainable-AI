import streamlit as st
import numpy as np
import joblib


st.set_page_config(
    page_title="Anemia DSS",
    page_icon="🩸",
    layout="wide"
)

st.markdown(
    """
    <style>
    /* MAIN TITLE */
    .main-title {
        color: black !important;
        font-size: 50px !important;
        font-weight: 900 !important;
        text-align: center !important;
    }
    /* SUB TITLE */
    .sub-title {
        color: black !important;
        font-size: 32px !important;
        font-weight: 900 !important;
    }
    /* INPUT LABELS */
    div[data-testid="stTextInput"] label,
    div[data-testid="stSelectbox"] label {
        font-weight: 900 !important;
        color: black !important;
        font-size: 28px !important;
    }
    /* INPUT BOX TEXT */
    input {
        font-size: 22px !important;
        font-weight: 600 !important;
        color: black !important;
        background-color: rgba(255,255,255,0.85) !important;
    }
    /* SELECT BOX TEXT */
    .stSelectbox div[data-baseweb="select"] {
        font-size: 22px !important;
        font-weight: 600 !important;
        color: black !important;
        background-color: rgba(255,255,255,0.85) !important;
    }
    /* RED BUTTON */
    .red-button button {
        background-color: red !important;
        color: white !important;
        font-size: 24px !important;
        font-weight: 900 !important;
        border-radius: 10px !important;
        height: 55px !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)


model = joblib.load("rf_model.pkl")
scaler = joblib.load("scaler.pkl")

st.markdown("<h1 class='main-title'>Anemia Risk Predictor 🩸</h1>", unsafe_allow_html=True)
st.markdown("<h3 class='sub-title'>Enter Patient Information</h3>", unsafe_allow_html=True)


age = st.text_input("Age (years)", value=str(st.session_state.get("age", "")))
gender = st.selectbox(
    "Gender",
    ["Select", "Female", "Male"],
    index=["Select", "Female", "Male"].index(st.session_state.get("gender", "Select"))
)
hb   = st.text_input("Hemoglobin (g/dL)", value=str(st.session_state.get("hb", "")))
rbc  = st.text_input("RBC (10⁶/μL)", value=str(st.session_state.get("rbc", "")))
pcv  = st.text_input("PCV (%)", value=str(st.session_state.get("pcv", "")))
mcv  = st.text_input("MCV (fL)", value=str(st.session_state.get("mcv", "")))
mch  = st.text_input("MCH (pg)", value=str(st.session_state.get("mch", "")))
mchc = st.text_input("MCHC (g/dL)", value=str(st.session_state.get("mchc", "")))

st.markdown("<div class='red-button'>", unsafe_allow_html=True)
next_clicked = st.button("Next ➜")
st.markdown("</div>", unsafe_allow_html=True)
if next_clicked:
    if (not age or not hb or not rbc or not pcv or not mcv or not mch or not mchc or gender == "Select"):
        st.error("⚠ Please fill all fields!")
    else:
        st.session_state.age = float(age)
        st.session_state.gender = gender
        st.session_state.hb = float(hb)
        st.session_state.rbc = float(rbc)
        st.session_state.pcv = float(pcv)
        st.session_state.mcv = float(mcv)
        st.session_state.mch = float(mch)
        st.session_state.mchc = float(mchc)

        gender_val = 1 if gender == "Female" else 0
        X = np.array([[gender_val, float(age), float(hb), float(rbc), float(pcv), float(mcv), float(mch), float(mchc)]])
        st.session_state.pred_input = scaler.transform(X)
        st.switch_page("pages/Result.py")
