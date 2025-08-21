import streamlit as st
import pandas as pd
import pickle
import os

# --- Load your trained model ---
script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, "flight_price_model.pkl")

with open(model_path, "rb") as f:
    model = pickle.load(f)

st.title("✈️ Flight Price Prediction")
st.write("Enter flight details below to predict the ticket price.")

# --- Feature Inputs ---
airline = st.selectbox("Airline (encoded)", [0.0, 1.0])
source = st.selectbox("Source (encoded)", [0.0, 1.0])
destination = st.selectbox("Destination (encoded)", [0.0, 1.0])
total_stops = st.number_input("Total Stops", min_value=0, max_value=3, value=1)

journey_day = st.number_input("Journey Day", min_value=1, max_value=31, value=15)
journey_month = st.number_input("Journey Month", min_value=1, max_value=12, value=8)
journey_weekday = st.number_input("Journey Weekday (0=Mon, 6=Sun)", min_value=0, max_value=6, value=2)

dep_hour = st.number_input("Departure Hour (0-23)", min_value=0, max_value=23, value=9)
arrival_hour = st.number_input("Arrival Hour (0-23)", min_value=0, max_value=23, value=13)
next_day_arrival = st.selectbox("Next Day Arrival", [0, 1])
duration_total_mins = st.number_input("Duration (minutes)", min_value=30, max_value=2000, value=240)

# --- Predict Button ---
if st.button("Predict Price"):
    input_data = pd.DataFrame([{
        'Airline': airline,
        'Source': source,
        'Destination': destination,
        'Total_Stops': total_stops,
        'Journey_Day': journey_day,
        'Journey_Month': journey_month,
        'Journey_Weekday': journey_weekday,
        'Dep_hour': dep_hour,
        'Arrival_Hour': arrival_hour,
        'Next_Day_Arrival': next_day_arrival,
        'Duration_total_mins': duration_total_mins
    }])
    
    predicted_price = model.predict(input_data)[0]
    st.success(f"💰 Predicted Flight Price: {predicted_price:.2f}")
