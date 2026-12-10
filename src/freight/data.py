from __future__ import annotations

import pandas as pd

from .config import resolve

TRAIN_COLS = [
    "load_id", "pickup", "delivery", "pickup_lat", "pickup_lon", "delivery_lat",
    "delivery_lon", "distance", "equipment", "weight", "date", "market_index",
    "quote_signal", "posted_rate",
]


def load_train(cfg: dict) -> pd.DataFrame:
    df = pd.read_csv(resolve(cfg, "train"), parse_dates=["date"])
    missing = set(TRAIN_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"train file missing columns: {sorted(missing)}")
    if df["load_id"].duplicated().any():
        raise ValueError("duplicate load_id in train")
    return df


def load_validation(cfg: dict) -> pd.DataFrame:
    df = pd.read_csv(resolve(cfg, "validation"), parse_dates=["date"])
    if df["load_id"].duplicated().any():
        raise ValueError("duplicate load_id in validation")
    return df


def load_december(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(resolve(cfg, "december"), parse_dates=["date"])


def load_template(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(resolve(cfg, "template"))
