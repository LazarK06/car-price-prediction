"""Definicija cilja i pretprocesora za numericke i kategorijske podatke."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "price_usd"
NUMERIC_FEATURES = ["year", "mileage_km", "volume_cm3", "car_age", "mileage_per_year", "engine_volume_liters", "is_newer_car", "is_high_mileage"]
CATEGORICAL_FEATURES = ["make", "model", "brand_model", "condition", "fuel_type", "color", "transmission", "drive_unit", "segment"]


def build_preprocessor(numeric_features=None, categorical_features=None):
    numeric_features = numeric_features or NUMERIC_FEATURES
    categorical_features = categorical_features or CATEGORICAL_FEATURES
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5))])
    return ColumnTransformer([("numeric", numeric, numeric_features), ("categorical", categorical, categorical_features)],
                             remainder="drop", sparse_threshold=1.0)


def split_features_target(data):
    from feature_engineering import add_features
    featured = add_features(data)
    usable_num = [c for c in NUMERIC_FEATURES if c in featured]
    usable_cat = [c for c in CATEGORICAL_FEATURES if c in featured]
    X = featured[usable_num + usable_cat].copy()
    y = featured[TARGET].astype(float)
    return X, y, usable_num, usable_cat
