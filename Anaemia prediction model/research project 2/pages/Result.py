import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="Analysis Result", page_icon="📈", layout="wide")

model = joblib.load("rf_model.pkl")

# Ensure data exists
if "pred_input" not in st.session_state:
    st.warning("No input data found. Please go back to input page.")
    st.page_link("app.py", label="⬅ Go to Input Page")
    st.stop()

# Predict
prediction = model.predict(st.session_state.pred_input)[0]
proba = model.predict_proba(st.session_state.pred_input)[0]

st.title("Analysis Results 📊")

st.subheader("Prediction")
st.write("### **Non-Anemic**" if prediction == 0 else "### **Anemic**")

st.subheader("Patient Parameters")
st.write(f"**Age:** {st.session_state.age}")
st.write(f"**Gender:** {st.session_state.gender}")
st.write(f"**Hemoglobin:** {st.session_state.hb} g/dL")
st.write(f"**RBC:** {st.session_state.rbc}")
st.write(f"**PCV:** {st.session_state.pcv}")
st.write(f"**MCV:** {st.session_state.mcv}")
st.write(f"**MCH:** {st.session_state.mch}")
st.write(f"**MCHC:** {st.session_state.mchc}")

st.subheader("Confidence Score")

classes = ["Non-Anemic", "Anemic"]
colors = ["#008000", "#FF0000"]

for cls, p, col in zip(classes, proba, colors):
    st.markdown(f"**{cls}**")
    st.markdown(f"""
        <div style="background:#eee; height:24px;border-radius:12px;">
            <div style="background:{col}; width:{p*100}%; height:24px; 
                        border-radius:12px; text-align:center; color:white; font-weight:bold;">
                {p*100:.2f}%
            </div>
        </div>
    """, unsafe_allow_html=True)

if st.button("⬅ Back to Input Page"):
    st.switch_page("input.py")
