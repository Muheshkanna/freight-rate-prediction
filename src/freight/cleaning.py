"""Data-quality fixes.

Every fix is a separate function and returns how many rows it touched, so the
audit can be quoted verbatim in the report / Loom. Reference tables are built
from *input features only* (never the target), so fitting them on train +
validation inputs does not leak labels.

Issues found in the raw data (see reports/report.md for numbers):
  1. `weight`: ~0.6% missing, ~0.6% negative (sign error), 2.5% pinned at 47,500 (cap).
  2. `distance` is internally consistent per lane (std ~2.2%), has a 70-mile floor,
     and is trusted. The lat/lon columns are unreliable for some cities (great-circle
     distance disagrees with `distance`), so coordinates are flagged, not used.
  3. `market_index`: ~0.8% missing.
  4. `quote_signal`: no missing values, but it has almost no relationship with
     the rate (corr ~ -0.04) and is NOT a copy of the target -> no leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EARTH_RADIUS_MI = 3958.8


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return EARTH_RADIUS_MI * 2 * np.arcsin(np.sqrt(a))


def fit_reference(frames: list[pd.DataFrame], cfg: dict, train: pd.DataFrame) -> dict:
    """Lookup tables built from input features of all labelled/unlabelled loads."""
    allf = pd.concat(frames, ignore_index=True)
    lo, hi = cfg["cleaning"]["circuity_min"], cfg["cleaning"]["circuity_max"]

    allf = allf.assign(hav=haversine_miles(allf.pickup_lat, allf.pickup_lon,
                                           allf.delivery_lat, allf.delivery_lon))
    allf["circ"] = allf["distance"] / allf["hav"]
    good = allf[allf["circ"].between(lo, hi)]

    # city -> coordinates (verified unique per city in the audit)
    cities = pd.concat([
        allf[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
        allf[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    ]).drop_duplicates("city").set_index("city")

    return {
        "lane_distance": good.groupby(["pickup", "delivery"])["distance"].median(),
        "global_circuity": float(good["circ"].median()),
        "daily_market_index": allf.groupby("date")["market_index"].mean(),
        "daily_quote_signal": allf.groupby("date")["quote_signal"].mean(),
        "weight_median": train.assign(w=train["weight"].abs()).groupby("equipment")["w"].median(),
        "cities": cities,
    }


def fix_weight(df: pd.DataFrame, ref: dict) -> int:
    neg = df["weight"] < 0
    miss = df["weight"].isna()
    df["weight_was_negative"] = neg.astype(int)
    df["weight_was_missing"] = miss.astype(int)
    df["weight"] = df["weight"].abs()
    fill = df["equipment"].map(ref["weight_median"])
    df["weight"] = df["weight"].fillna(fill)
    return int(neg.sum() + miss.sum())


def flag_coordinate_mismatch(df: pd.DataFrame, ref: dict, cfg: dict) -> int:
    """Diagnostic only - `distance` is NOT modified.

    Audit result: within a lane `distance` is very consistent (std ~2.2% of the
    lane median, max 1.29x), and the rate follows it. The inconsistent column is
    the lat/lon of some cities: great-circle distance disagrees with `distance`
    (e.g. Allentown -> New York are <1 mile apart by coordinates). A 70-mile floor
    on `distance` also exists. We therefore trust `distance`, do not use lat/lon
    as model inputs, and just count the mismatching rows for the report.
    """
    lo, hi = cfg["cleaning"]["circuity_min"], cfg["cleaning"]["circuity_max"]
    df["hav"] = haversine_miles(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    circ = df["distance"] / df["hav"]
    bad = ~circ.between(lo, hi) & (df["distance"] > 70.0)
    df["coords_inconsistent"] = bad.astype(int)
    return int(bad.sum())


def fix_market_index(df: pd.DataFrame, ref: dict) -> int:
    miss = df["market_index"].isna()
    df["market_index_was_missing"] = miss.astype(int)
    df["market_index"] = df["market_index"].fillna(df["date"].map(ref["daily_market_index"]))
    return int(miss.sum())


def clean(df: pd.DataFrame, ref: dict, cfg: dict, verbose: bool = False) -> pd.DataFrame:
    df = df.copy()
    log = {
        "weight_fixed": fix_weight(df, ref),
        "coords_inconsistent_flagged": flag_coordinate_mismatch(df, ref, cfg),
        "market_index_filled": fix_market_index(df, ref),
    }
    df.attrs["cleaning_log"] = log
    if verbose:
        print(f"[clean] {len(df):,} rows -> {log}")
    return df


def prepare_december(dec: pd.DataFrame, ref: dict) -> pd.DataFrame:
    """December chart rows only have lane/equipment/weight/distance/date.

    Coordinates come from the city lookup; `market_index` / `quote_signal` are
    set to the *daily average of the provided validation.csv inputs* for that
    date (those inputs are given for every December date, so this is legitimate
    and keeps train / validation / December on one feature definition).
    """
    d = dec.copy()
    for side in ("pickup", "delivery"):
        d[f"{side}_lat"] = d[side].map(ref["cities"]["lat"])
        d[f"{side}_lon"] = d[side].map(ref["cities"]["lon"])
    d["market_index"] = d["date"].map(ref["daily_market_index"])
    d["quote_signal"] = d["date"].map(ref["daily_quote_signal"])
    if d[["market_index", "quote_signal", "pickup_lat", "delivery_lat"]].isna().any().any():
        raise ValueError("could not resolve coordinates / daily signals for December rows")
    d["distance"] = d["distance"].astype(float)
    d["weight"] = d["weight"].astype(float)
    d["weight_was_missing"] = 0
    return d
