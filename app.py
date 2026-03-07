import streamlit as st
import pandas as pd
import pickle
from datetime import datetime

# Page config
st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="centered"
)

# Load model
model = pickle.load(open("car_price_model.pkl", "rb"))
model_columns = pickle.load(open("model_columns.pkl", "rb"))

# Title
st.title("🚗 Car Price Prediction")
st.markdown("Predict the **estimated selling price** of a car using Machine Learning.")

st.divider()

# Sidebar Inputs
st.sidebar.header("Enter Car Details")

year = st.sidebar.slider("Manufacturing Year", 2000, 2025, 2015)
km_driven = st.sidebar.slider("KM Driven", 0, 300000, 50000)
owner = st.sidebar.selectbox("Number of Previous Owners", [0,1,2,3])

fuel = st.sidebar.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
seller_type = st.sidebar.selectbox("Seller Type", ["Dealer", "Individual"])
transmission = st.sidebar.selectbox("Transmission", ["Manual", "Automatic"])

car_age = datetime.now().year - year

st.write(f"📅 **Car Age:** {car_age} years")

st.divider()

# Prediction button
if st.button("🔍 Predict Car Price"):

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

    st.success("### 💰 Estimated Selling Price")
    st.metric(label="Predicted Price", value=f"{prediction[0]:.2f} Lakh")

    st.info("⚠️ This prediction is based on historical data and may vary depending on market conditions.")

st.divider()

