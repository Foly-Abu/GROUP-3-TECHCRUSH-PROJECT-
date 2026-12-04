import joblib
import numpy as np
import pandas as pd
import requests
from datetime import date, timedelta
FEATURE_COLS = [
    "temp_mean",
    "temp_max",
    "rh_mean",
    "rh_max",
    "dewpoint_mean",
    "precip_sum",
    "soil_temp_mean",
    "soil_moist_mean",
]
HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "soil_temperature_0_to_7cm",
    "soil_moisture_0_to_7cm",
]


def load_model(model_path: str):
    return joblib.load(model_path)


ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def fetch_open_meteo_range(
    lat: float,
    lon: float,
    start_date: date,
    end_date: date,
    timezone: str = "Africa/Lagos",
) -> pd.DataFrame:
    start_str = start_date.isoformat()
    end_str = end_date.isoformat()
    # Use archive API for dates older than ~1 days ago; forecast API for recent/upcoming windows
    today = date.today()
    url = ARCHIVE_URL if end_date < (
        today - timedelta(days=1)) else FORECAST_URL
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(HOURLY_VARS),
        "start_date": start_str,
        "end_date": end_str,
        "timezone": timezone,
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    hourly = resp.json().get("hourly", {})
    df = pd.DataFrame(hourly)
    if df.empty or "time" not in df.columns:
        raise ValueError(
            f"Open-Meteo returned no hourly data for {start_str} to {end_str}.")
    return df


def reverse_geocode_location(lat: float, lon: float) -> str:
    """Resolve (lat, lon) to a human-readable town/state/country name."""
    try:
        url = "https://api.bigdatacloud.net/data/reverse-geocode-client"
        params = {
            "latitude": lat,
            "longitude": lon,
            "localityLanguage": "en",
        }
        resp = requests.get(url, params=params, timeout=5)
        resp.raise_for_status()
        data = resp.json()
        parts = [
            data.get("locality") or data.get("city"),
            data.get("principalSubdivision"),
            data.get("countryName"),
        ]
        clean_parts = [p for p in parts if p]
        if clean_parts:
            # Remove consecutive duplicates (e.g., "Lagos, Lagos")
            deduped = list(dict.fromkeys(clean_parts))
            return ", ".join(deduped)
    except Exception:
        pass
    return f"Custom Location ({lat:.2f}, {lon:.2f})"


def fetch_open_meteo_hourly(
    lat: float,
    lon: float,
    forecast_days: int = 7,
    timezone: str = "Africa/Lagos",
) -> pd.DataFrame:
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(HOURLY_VARS),
        "forecast_days": forecast_days,
        "timezone": timezone,
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    hourly = resp.json().get("hourly", {})
    df = pd.DataFrame(hourly)
    if df.empty or "time" not in df.columns:
        raise ValueError("Open-Meteo returned empty hourly data.")
    return df


def aggregate_daily_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df["time"] = pd.to_datetime(df["time"])
    df["date"] = df["time"].dt.floor("D")
    df.columns = [
        col.split("(")[0].strip() if col not in ("time", "date") else col
        for col in df.columns
    ]
    daily_df = (
        df.groupby("date", as_index=False)
        .agg(
            temp_mean=("temperature_2m", "mean"),
            temp_max=("temperature_2m", "max"),
            rh_mean=("relative_humidity_2m", "mean"),
            rh_max=("relative_humidity_2m", "max"),
            dewpoint_mean=("dew_point_2m", "mean"),
            precip_sum=("precipitation", "sum"),
            soil_temp_mean=("soil_temperature_0_to_7cm", "mean"),
            soil_moist_mean=("soil_moisture_0_to_7cm", "mean"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    return daily_df


def score_risk_for_date(
    raw_df: pd.DataFrame,
    model,
    as_of_date=None,
    horizon_days: int = 5,
    feature_cols: list[str] = FEATURE_COLS,
) -> dict:
    daily_df = aggregate_daily_features(raw_df)
    if daily_df.empty:
        raise ValueError("No daily weather rows produced.")
    target_ts = (
        pd.Timestamp(as_of_date).floor("D")
        if as_of_date is not None
        else daily_df["date"].iloc[0]
    )
    row = daily_df[daily_df["date"] == target_ts]
    if row.empty:
        raise ValueError(f"No forecast row found for {target_ts.date()}.")
    missing = [c for c in feature_cols if c not in row.columns]
    if missing:
        raise KeyError(f"Missing required feature columns: {missing}")
    X_row = row[feature_cols]
    prob = float(model.predict_proba(X_row)[:, 1][0])
    pred = int(model.predict(X_row)[0])
    return {
        "as_of_date": target_ts.date(),
        "window_start": (target_ts + pd.Timedelta(days=1)).date(),
        "window_end": (target_ts + pd.Timedelta(days=horizon_days)).date(),
        "pred_risk_5days": pred,
        "risk_probability": prob,
        "features": row[feature_cols].iloc[0].to_dict(),
    }
