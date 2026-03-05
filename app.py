import streamlit as st
import pandas as pd
import pickle

# Load model
model = pickle.load(open("car_price_model.pkl", "rb"))
model_columns = pickle.load(open("model_columns.pkl", "rb"))

st.title("🚗 Car Price Prediction App")

year = st.number_input("Year", 2000, 2025)
km_driven = st.number_input("KM Driven", 0, 500000)
owner = st.selectbox("Owner", [0,1,2,3])

fuel = st.selectbox("Fuel", ["Petrol", "Diesel", "CNG"])
seller_type = st.selectbox("Seller Type", ["Dealer", "Individual"])
transmission = st.selectbox("Transmission", ["Manual", "Automatic"])

if st.button("Predict Price"):

    input_dict = {
        "Year": year,
        "KM_Driven": km_driven,
        "Owner": owner,
        "Fuel": fuel,
        "Seller_Type": seller_type,
        "Transmission": transmission
    }

    input_df = pd.DataFrame([input_dict])
    input_df = pd.get_dummies(input_df)

    for col in model_columns:
        if col not in input_df:
            input_df[col] = 0

    input_df = input_df[model_columns]

    prediction = model.predict(input_df)

    st.success(f"Predicted Price: {prediction[0]:.2f} Lakh")