import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Adult Income Prediction", page_icon="💰")
st.title("Adult Income Prediction")
st.caption("Valeurs normalisées/encodées, comme attendu par le modèle.")

col1, col2 = st.columns(2)
with col1:
    education_num = st.number_input("education-num", value=1.13, format="%.4f")
    relationship = st.number_input("relationship", value=-0.28, format="%.4f")
    age = st.number_input("age", value=0.03, format="%.4f")
    hours_per_week = st.number_input("hours-per-week", value=-0.04, format="%.4f")
with col2:
    capital_gain = st.number_input("capital-gain", value=0.15, format="%.4f")
    sex = st.number_input("sex", value=0.70, format="%.4f")
    marital_status = st.number_input("marital-status", value=0.92, format="%.4f")
    capital_loss = st.number_input("capital-loss", value=-0.22, format="%.4f")

if st.button("Prédire", type="primary"):
    payload = {
        "education-num": education_num,
        "relationship": relationship,
        "age": age,
        "hours-per-week": hours_per_week,
        "capital-gain": capital_gain,
        "sex": sex,
        "marital-status": marital_status,
        "capital-loss": capital_loss,
    }
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        r.raise_for_status()
        res = r.json()
        st.success(f"Prédiction : {res['prediction']}")
        st.metric("Probabilité", f"{res['probability']:.2%}")
    except Exception as e:
        st.error(f"Erreur API : {e}")
