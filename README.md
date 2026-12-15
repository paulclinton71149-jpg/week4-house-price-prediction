# Week 4 — House Price Prediction System

An end-to-end beginner ML project that predicts house prices using **Linear Regression** and provides a Streamlit interface.

## Features
- Loads and cleans housing data with Pandas
- Explores the dataset using summary statistics and correlations
- Splits data into training and testing sets
- Trains a Scikit-learn Linear Regression model
- Evaluates with MAE, RMSE and R²
- Saves the trained model with Joblib
- Loads the saved model in a Streamlit prediction app

## Dataset note
`data/housing.csv` is a **synthetic learning dataset** created for this project. It is not real estate market data. Replace it with a properly licensed local housing dataset for realistic results. The target price is expressed in lakhs.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Train and evaluate
```bash
python train_model.py
```
This creates `model/house_price_model.joblib` and `model/metrics.json`.

## Run the Streamlit app
```bash
streamlit run app.py
```
Open the local URL printed by Streamlit and enter property details.

## Project structure
```text
week4-house-price-prediction/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── housing.csv
└── model/                 # generated after training
```

## GitHub
Suggested repository name: `week4-house-price-prediction`
Do not upload virtual environments. You may upload the generated model file after training, or document the training command so others can reproduce it.

## Limitations
Linear Regression assumes a linear relationship between features and price. Real prices depend on many additional factors (location, property condition, market trends, legal status, etc.). Use this as an educational prototype only.
