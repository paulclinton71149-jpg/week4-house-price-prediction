"""Train and evaluate a Linear Regression house-price model."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "housing.csv"
MODEL_PATH = ROOT / "model" / "house_price_model.joblib"
METRICS_PATH = ROOT / "model" / "metrics.json"
FEATURES = ["area_sqft", "bedrooms", "bathrooms", "age_years",
            "distance_to_city_km", "parking_spaces"]
TARGET = "price_lakhs"

def main():
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates()
    for col in FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=FEATURES + [TARGET])
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "mae_lakhs": round(float(mean_absolute_error(y_test, predictions)), 3),
        "rmse_lakhs": round(float(mean_squared_error(y_test, predictions) ** 0.5), 3),
        "r2": round(float(r2_score(y_test, predictions)), 4),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test))
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print("Model saved to:", MODEL_PATH)
    print("Evaluation:", json.dumps(metrics, indent=2))
    print("\nFeature coefficients:")
    for name, coef in zip(FEATURES, model.coef_):
        print(f"{name}: {coef:.4f}")

if __name__ == "__main__":
    main()
