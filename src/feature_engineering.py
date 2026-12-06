"""Izvodi karakteristike koje opisuju starost i koriscenje vozila."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def add_features(data: pd.DataFrame, reference_year: int | None = None) -> pd.DataFrame:
    df = data.copy()
    year_now = reference_year or pd.Timestamp.now().year
    if "year" in df:
        df["car_age"] = (year_now - pd.to_numeric(df["year"], errors="coerce")).clip(lower=0)
        df["is_newer_car"] = (df["car_age"] <= 5).astype("int8")
    if "mileage_km" in df:
        mileage = pd.to_numeric(df["mileage_km"], errors="coerce")
        age = df.get("car_age", pd.Series(1, index=df.index)).clip(lower=1)
        df["mileage_per_year"] = mileage / age
        df["is_high_mileage"] = (mileage >= 250_000).astype("int8")
    if "volume_cm3" in df:
        df["engine_volume_liters"] = pd.to_numeric(df["volume_cm3"], errors="coerce") / 1000
    if {"make", "model"}.issubset(df.columns):
        df["brand_model"] = df["make"].astype("string").fillna("unknown") + "_" + df["model"].astype("string").fillna("unknown")
        df["brand_model"] = df["brand_model"].astype(object)
    return df


if __name__ == "__main__":
    from data_cleaning import load_and_clean
    output = ROOT / "data" / "cars_features.csv"
    add_features(load_and_clean()).to_csv(output, index=False)
    print(f"Sacuvane izvedene karakteristike u {output}")
