"""Chronological splits. Random K-fold is never used: validation.csv lies entirely
in the future of train_test.csv, so a random split would overstate accuracy."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _split(df: pd.DataFrame, start: str, end: str):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    train_idx = np.flatnonzero((df["date"] < start).to_numpy())
    test_idx = np.flatnonzero(((df["date"] >= start) & (df["date"] < end)).to_numpy())
    assert len(train_idx) and len(test_idx), "empty split"
    assert df["date"].iloc[train_idx].max() < df["date"].iloc[test_idx].min(), "train overlaps test in time"
    return train_idx, test_idx


def expanding_window_folds(df: pd.DataFrame, folds: list[dict]):
    for f in folds:
        tr, te = _split(df, f["start"], f["end"])
        yield f["start"], tr, te


def holdout_split(df: pd.DataFrame, holdout: dict):
    return _split(df, holdout["start"], holdout["end"])
