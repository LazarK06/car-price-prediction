"""Trenira i cuva finalni regresioni pipeline."""

from pathlib import Path
import joblib
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from data_cleaning import load_and_clean
from data_preprocessing import build_preprocessor, split_features_target

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "car_price_model.joblib"


def train_model(data=None, model_path: str | Path = MODEL_PATH, random_state: int = 42):
    data = data if data is not None else load_and_clean()
    X, y, numeric, categorical = split_features_target(data)
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=random_state)
    pipeline = Pipeline([("preprocessor", build_preprocessor(numeric, categorical)),
                         ("regressor", ExtraTreesRegressor(n_estimators=40, min_samples_leaf=2,
                                                            max_features=0.9, n_jobs=-1, random_state=random_state))])
    pipeline.fit(X_train, y_train)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path, compress=("lzma", 3))
    return pipeline


if __name__ == "__main__":
    train_model()
    print(f"Model je sacuvan u {MODEL_PATH}")
