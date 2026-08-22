import streamlit as st
import requests

st.title("HR Job Change Predictor")

city_development_index = st.number_input(
    "City Development Index",
    value=0.62
)

training_hours = st.number_input(
    "Training Hours",
    value=50
)

experience = st.number_input(
    "Experience (years)",
    value=5,
    step=1
)

company_size = st.number_input(
    "Company Size (1-8)",
    value=4
)

if st.button("Predict"):

    data = {
        "city_development_index": city_development_index,
        "training_hours": int(training_hours),
        "experience": int(experience),
        "company_size": int(company_size)
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=data
        )

        response.raise_for_status()

        result = response.json()

        label = (
            "Will Change Job 🚨"
            if result["prediction"] == 1
            else "Will Stay ✅"
        )

        st.success(f"Prediction: {label}")

    except Exception as e:
        st.error(f"Error: {e}")