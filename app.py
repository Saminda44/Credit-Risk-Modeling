import streamlit as st
import pandas as pd
import joblib

model = joblib.load("extra_trees_credit_model.pkl")
encoders = {col: joblib.load(f"{col}_encoder.okl") for col in ["Sex","Housing","Saving accounts","Checking account"]}

st.title("Credit Risk Predict App")
st.write("Enter applicant information to predict if the predict if the credit risk is good or bad")

age = st.number_input("Age", min_value=18, max_value=80, value=30)
sex = st.selectbox("Sex", ["male","female"])
job = st.number_input("Job (0-3)", min_value=0, max_value=3, value=1)
housing = st.selectbox("Housing", ["own","rent","free"])
saving_accounts = st.selectbox("Saving Account", ["little","moderate","rich","quite rich"])
checking_accounts = st.selectbox("Checking Account", ["little","moderate","rich"])
credit_amount = st.number_input("Credit Amount", min_value=0, value=1000)
duration = st.number_input("Duration (months)", min_value=1,value=12)

input_df = pd.DataFrame({
    "Age": [age],
    "Sex": [encoders["Sex"].tranform([sex])[0]],
    "Job": [job],
    "Housing": [encoders["Housing"].tranform([housing])[0]],
    "Saving accounts":[encoders["Saving accounts"].tranform([saving_accounts])[0]],
    "Checking accounts":[encoders["Checking accounts"].tranform([checking_accounts])[0]],
    "Credit amount": [credit_amount],
    "Duration": [duration]
    })

if st.button("Predict Risk"):
    pred = model.predict(input_df)[0]