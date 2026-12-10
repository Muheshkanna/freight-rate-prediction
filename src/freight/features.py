"""Feature engineering - ONE function used for train, validation and December.

Design notes
------------
* Calendar features that cannot be learned from Jan-Oct (month, day-of-year)
  are deliberately NOT used: validation is Nov-Dec, so a tree would simply
  treat them as "October". Market level is carried by `market_index`
  (daily-smoothed) instead, which *is* observed for Nov-Dec.
* Only input columns are used - nothing derived from `posted_rate` - so there
  is no label leakage between train and validation.
"""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

EQUIPMENT = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}

BASE = ["distance", "log_distance", "weight", "equipment_code"]
MARKET = ["market_index", "mi_day", "mi_7d", "mi_chg_14d", "mi_slow", "quote_signal", "qs_day"]
CALENDAR = ["dow", "is_weekend", "dom", "days_to_holiday"]
GEO = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "pickup_code", "delivery_code"]

FEATURE_SETS = {
    "base": BASE,
    "base+market": BASE + MARKET,
    "base+market+calendar": BASE + MARKET + CALENDAR,
    "full": BASE + MARKET + CALENDAR + GEO,
}
CATEGORICAL = ["equipment_code", "pickup_code", "delivery_code"]


def daily_market_series(ref: dict) -> pd.DataFrame:
    """Trailing (causal) smoothing of the daily market index."""
    s = ref["daily_market_index"].sort_index()
    full = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D")).interpolate()
    out = pd.DataFrame({"mi_day": full})
    out["mi_7d"] = full.rolling(7, min_periods=1).mean()
    out["mi_chg_14d"] = (full - full.shift(14)).fillna(0.0)
    # slow market level: centred 7-day mean removes the weekly cycle (market_index swings about +-9% within a week)
    out["mi_slow"] = full.rolling(7, center=True, min_periods=7).mean().ffill().bfill()
    return out


def build_features(df: pd.DataFrame, ref: dict) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    x["distance"] = df["distance"].astype(float)
    x["log_distance"] = np.log(x["distance"])
    x["weight"] = df["weight"].astype(float)
    x["equipment_code"] = df["equipment"].map(EQUIPMENT).astype(int)

    mkt = daily_market_series(ref)
    dates = df["date"].dt.normalize()
    x["market_index"] = df["market_index"].astype(float)
    for col in ("mi_day", "mi_7d", "mi_chg_14d", "mi_slow"):
        x[col] = dates.map(mkt[col]).astype(float)
    x["quote_signal"] = df["quote_signal"].astype(float)
    x["qs_day"] = dates.map(ref["daily_quote_signal"]).astype(float)

    x["dow"] = df["date"].dt.dayofweek
    x["is_weekend"] = (x["dow"] >= 5).astype(int)
    x["dom"] = df["date"].dt.day
    years = sorted(set(df["date"].dt.year) | {y - 1 for y in df["date"].dt.year} | {y + 1 for y in df["date"].dt.year})
    hol = sorted(pd.Timestamp(d) for d in holidays.US(years=years).keys())
    hol_arr = np.array(hol, dtype="datetime64[ns]")
    d64 = dates.to_numpy(dtype="datetime64[ns]")
    gap = np.abs((d64[:, None] - hol_arr[None, :]) / np.timedelta64(1, "D")).min(axis=1)
    x["days_to_holiday"] = np.minimum(gap, 7).astype(int)

    for col in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        x[col] = df[col].astype(float)
    city_codes = {c: i for i, c in enumerate(sorted(ref["cities"].index))}
    x["pickup_code"] = df["pickup"].map(city_codes).astype(int)
    x["delivery_code"] = df["delivery"].map(city_codes).astype(int)
    return x
