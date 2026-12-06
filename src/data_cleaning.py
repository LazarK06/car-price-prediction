"""Ucitavanje i osnovno ciscenje oglasa za polovne automobile."""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLUMN_MAP = {
    "make": "make", "model": "model", "priceUSD": "price_usd", "year": "year",
    "condition": "condition", "mileage(kilometers)": "mileage_km",
    "fuel_type": "fuel_type", "volume(cm3)": "volume_cm3", "color": "color",
    "transmission": "transmission", "drive_unit": "drive_unit", "segment": "segment",
}
TEXT_COLUMNS = ["make", "model", "condition", "fuel_type", "color", "transmission", "drive_unit", "segment"]


def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    """Standardizuje kolone i vrednosti i odbacuje neupotrebljive ciljne redove."""
    df = data.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns=COLUMN_MAP)
    required = {"price_usd", "year", "mileage_km"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Nedostaju obavezne kolone: {sorted(missing)}")

    for col in TEXT_COLUMNS:
        if col in df:
            df[col] = df[col].astype("string").str.strip().str.lower()
            df[col] = df[col].replace({"": pd.NA, "nan": pd.NA, "none": pd.NA, "null": pd.NA})
            df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    for col in ("price_usd", "year", "mileage_km", "volume_cm3"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["price_usd", "year", "mileage_km"])
    df = df[df["price_usd"] > 0]
    # Nemoguce fizicke vrednosti oznacavamo kao nedostajuce kako bi ih imputator obradio.
    df.loc[~df["year"].between(1950, pd.Timestamp.now().year + 1), "year"] = np.nan
    df.loc[df["mileage_km"] < 0, "mileage_km"] = np.nan
    if "volume_cm3" in df:
        df.loc[~df["volume_cm3"].between(500, 10000), "volume_cm3"] = np.nan
    # Identicni oglasi mogu vestacki da povecaju znacaj ponovljenih primera.
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def load_and_clean(path: str | Path = ROOT / "data" / "cars.csv") -> pd.DataFrame:
    return clean_data(pd.read_csv(path))


if __name__ == "__main__":
    source = ROOT / "data" / "cars.csv"
    output = ROOT / "data" / "cars_clean.csv"
    cleaned = load_and_clean(source)
    cleaned.to_csv(output, index=False)
    print(f"Sacuvano {len(cleaned):,} redova u {output}")
