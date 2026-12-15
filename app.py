"""Streamlit interface for the trained house-price model."""
from pathlib import Path
import joblib
import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "house_price_model.joblib"

st.set_page_config(page_title="House Price Predictor", page_icon="🏡", layout="centered")
st.title("🏡 House Price Prediction")
st.write("Estimate a property's price using a Linear Regression model.")
st.caption("Learning project: the included dataset is synthetic, so predictions are demonstrations—not market valuations.")

if not MODEL_PATH.exists():
    st.warning("Model file not found. First run: python train_model.py")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
features = bundle["features"]

with st.form("prediction_form"):
    area = st.number_input("Area (sq. ft.)", min_value=200, max_value=10000, value=1200, step=50)
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=2)
    bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)
    age = st.number_input("Property age (years)", min_value=0, max_value=150, value=5)
    distance = st.number_input("Distance to city centre (km)", min_value=0.0, max_value=100.0, value=5.0, step=0.5)
    parking = st.number_input("Parking spaces", min_value=0, max_value=10, value=1)
    submitted = st.form_submit_button("Predict house price")

if submitted:
    row = pd.DataFrame([[area, bedrooms, bathrooms, age, distance, parking]], columns=features)
    prediction = float(model.predict(row)[0])
    st.success(f"Estimated price: ₹{prediction:.2f} lakh")
    st.info("This is a model estimate based on the sample training data, not a property appraisal.")
