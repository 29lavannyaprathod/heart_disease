import streamlit as st
import pandas as pd
import pickle

st.title("❤️ Heart Disease Prediction")

# Load model + columns
model = pickle.load(open("model/heart_model.pkl", "rb"))
columns = pickle.load(open("model/columns.pkl", "rb"))

st.write("Enter details:")

# Inputs
age = st.number_input("Age", 20, 100, 50)
sex = st.selectbox("Sex", ["Male", "Female"])
cp = st.selectbox("Chest Pain", ["typical angina", "atypical angina", "non-anginal", "asymptomatic"])
trestbps = st.number_input("BP", 80, 200, 120)
chol = st.number_input("Cholesterol", 100, 400, 200)
fbs = st.selectbox("FBS", [0, 1])
restecg = st.selectbox("Rest ECG", ["normal", "st-t abnormality", "lv hypertrophy"])
thalch = st.number_input("Max HR", 60, 220, 150)
exang = st.selectbox("Exercise Angina", [0, 1])
oldpeak = st.number_input("Oldpeak", 0.0, 6.0, 1.0)
slope = st.number_input("Slope", 0, 2, 1)
ca = st.number_input("CA", 0, 4, 0)
thal = st.selectbox("Thal", ["normal", "fixed defect", "reversible defect"])

# Create input dictionary
input_dict = {
    "age": age,
    "sex": sex,
    "cp": cp,
    "trestbps": trestbps,
    "chol": chol,
    "fbs": fbs,
    "restecg": restecg,
    "thalch": thalch,
    "exang": exang,
    "oldpeak": oldpeak,
    "slope": slope,
    "ca": ca,
    "thal": thal
}

# Convert to DataFrame
input_df = pd.DataFrame([input_dict])

# Apply same encoding
input_df = pd.get_dummies(input_df)

# Match training columns
input_df = input_df.reindex(columns=columns, fill_value=0)

# Predict
if st.button("Predict"):
    result = model.predict(input_df)

    if result[0] == 1:
        st.error("⚠️ High chance of Heart Disease")
    else:
        st.success("✅ Low chance of Heart Disease")