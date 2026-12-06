"""Evaluira sacuvani pipeline na odvojenom test skupu."""

from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from data_cleaning import load_and_clean
from data_preprocessing import split_features_target

ROOT = Path(__file__).resolve().parents[1]


def evaluate_model(model=None, data=None, model_path=ROOT / "models" / "car_price_model.joblib", random_state=42):
    data = data if data is not None else load_and_clean()
    X, y, _, _ = split_features_target(data)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
    model = model if model is not None else joblib.load(model_path)
    predictions = model.predict(X_test)
    metrics = {"MAE": mean_absolute_error(y_test, predictions),
               "MSE": mean_squared_error(y_test, predictions),
               "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
               "R2": r2_score(y_test, predictions)}
    examples = pd.DataFrame({"stvarna_cena": y_test, "predvidjena_cena": predictions})
    examples["apsolutna_greska"] = (examples["stvarna_cena"] - examples["predvidjena_cena"]).abs()
    examples = examples.head(10).reset_index(drop=True)
    return metrics, examples


if __name__ == "__main__":
    metrics, examples = evaluate_model()
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "final_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    examples.to_csv(ROOT / "reports" / "prediction_examples.csv", index=False)
    print(pd.Series(metrics).to_string(float_format=lambda x: f"{x:,.2f}"))
    print("\nPrimeri predikcija:\n", examples.round(2).to_string(index=False))
