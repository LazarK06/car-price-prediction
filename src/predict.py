"""Ucitaj model i proceni cenu oglasa za jedan automobil."""

from pathlib import Path
import joblib
import pandas as pd
from feature_engineering import add_features
from model_training import MODEL_PATH


def predict_price(car: dict, model_path: str | Path = MODEL_PATH) -> float:
    model = joblib.load(model_path)
    row = pd.DataFrame([car])
    row.columns = [str(c).strip() for c in row.columns]
    # Prihvata i originalna imena kolona iz CSV datoteke.
    row = row.rename(columns={"mileage(kilometers)": "mileage_km", "volume(cm3)": "volume_cm3"})
    for col in ("make", "model", "condition", "fuel_type", "color", "transmission", "drive_unit", "segment"):
        if col in row:
            row[col] = row[col].astype("string").str.strip().str.lower()
    features = add_features(row)
    return float(model.predict(features)[0])


if __name__ == "__main__":
    example = {"make": "volkswagen", "model": "golf", "year": 2014, "condition": "with mileage",
               "mileage_km": 180000, "fuel_type": "diesel", "volume_cm3": 1600, "color": "black",
               "transmission": "mechanics", "drive_unit": "front-wheel drive", "segment": "c"}
    print(f"Procena cene: ${predict_price(example):,.0f}")
