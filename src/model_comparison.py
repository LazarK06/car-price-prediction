"""Poredi regresione algoritme na istom podeljenom skupu."""

from pathlib import Path
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from data_cleaning import load_and_clean
from data_preprocessing import build_preprocessor, split_features_target

ROOT = Path(__file__).resolve().parents[1]


def compare_models(data=None, random_state=42):
    data = data if data is not None else load_and_clean()
    X, y, numeric, categorical = split_features_target(data)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
    models = {
        "Ridge Regression": Ridge(alpha=10, solver="lsqr"),
        "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=2, max_features=0.8, n_jobs=-1, random_state=random_state),
        "Extra Trees": ExtraTreesRegressor(n_estimators=40, min_samples_leaf=2, max_features=0.9, n_jobs=-1, random_state=random_state),
    }
    rows = []
    for name, estimator in models.items():
        pipeline = Pipeline([("preprocessor", build_preprocessor(numeric, categorical)), ("regressor", estimator)])
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        rows.append({"model": name, "MAE": mean_absolute_error(y_test, pred), "MSE": mse,
                     "RMSE": mse ** 0.5, "R2": r2_score(y_test, pred)})
    return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)


if __name__ == "__main__":
    results = compare_models()
    output = ROOT / "reports" / "model_comparison.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    print(results.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print(f"\nRezultati su sacuvani u {output}")
