
import streamlit as st
import pandas as pd
import joblib
from tensorflow.keras.models import load_model

# Load trained model and scaler
model = load_model("student_model.keras")
scaler = joblib.load("scaler.pkl")

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓"
)

st.title("🎓 Student Performance Prediction")
st.write("Enter student details to predict their final grade.")

st.subheader("Student Information")

age = st.number_input("Age", 15, 22, 17)
studytime = st.selectbox("Weekly Study Time", [1, 2, 3, 4])
failures = st.number_input("Past Class Failures", 0, 4, 0)
absences = st.number_input("Number of Absences", 0, 100, 0)

medu = st.selectbox("Mother's Education (0–4)", [0, 1, 2, 3, 4])
fedu = st.selectbox("Father's Education (0–4)", [0, 1, 2, 3, 4])

schoolsup = st.selectbox("Extra School Support", ["no", "yes"])
famsup = st.selectbox("Family Educational Support", ["no", "yes"])
paid = st.selectbox("Extra Paid Classes", ["no", "yes"])
activities = st.selectbox("Extra-curricular Activities", ["no", "yes"])
internet = st.selectbox("Internet Access", ["no", "yes"])

goout = st.selectbox("Going Out With Friends (1–5)", [1, 2, 3, 4, 5])
health = st.selectbox("Current Health (1–5)", [1, 2, 3, 4, 5])

if st.button("Predict Final Grade"):
    input_data = pd.DataFrame([{
        "age": age,
        "studytime": studytime,
        "failures": failures,
        "absences": absences,
        "Medu": medu,
        "Fedu": fedu,
        "schoolsup_yes": 1 if schoolsup == "yes" else 0,
        "famsup_yes": 1 if famsup == "yes" else 0,
        "paid_yes": 1 if paid == "yes" else 0,
        "activities_yes": 1 if activities == "yes" else 0,
        "internet_yes": 1 if internet == "yes" else 0,
        "goout": goout,
        "health": health
    }])

    
input_data = input_data[scaler.feature_names_in_]

input_scaled = scaler.transform(input_data)
prediction = model.predict(input_scaled, verbose=0)[0][0]


st.success(f"Predicted Final Grade: {prediction:.2f} / 20")