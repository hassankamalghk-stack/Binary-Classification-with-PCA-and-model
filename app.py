import streamlit as st
import numpy as np
import joblib

model = joblib.load("diabetes_model.pkl")
pca = joblib.load("pca.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Diabetes Prediction App")

features = []
feature_names = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

for name in feature_names:
    value = st.number_input(name, min_value=0.0)
    features.append(value)

if st.button("Predict"):
    data = np.array(features).reshape(1, -1)
    data_scaled = scaler.transform(data)
    data_pca = pca.transform(data_scaled)

    prediction = model.predict(data_pca)

    if prediction[0] == 1:
        st.error("Patient is Diabetic")
    else:
        st.success("Patient is Non-Diabetic")
