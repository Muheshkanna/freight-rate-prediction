"""Two-stage model (v2).

Stage A  robust (Huber) out-of-fold GBM on lane geometry flags *corrupted* training labels
         (rates that are x0.2-0.4 or x2.4-5.7 of what the lane implies; ~1.4% of rows) and, together with
         an OLS on [log market_index, days since 2025-01-01], separates the date-level market effect.
Stage B  final GBM on the cleaned rows, with the market effect subtracted from the log-target.

Why: with corrupted labels left in, market_index looked useless (it "hurt CV"). With them removed,
market_index + a slow trend explain ~73% of the day-to-day variation of the rate level (see
scripts/residual_analysis.py), and the model keeps working out-of-time because the market effect is
a low-dimensional linear term that extrapolates, unlike a tree split on market_index.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from .cleaning import haversine_miles

T0 = pd.Timestamp("2025-01-01")
WEIGHT_CAP = 47_500.0

GEO_FEATURES = [
    "distance", "log_distance", "inv_distance", "hav", "dist_ratio",
    "weight", "weight_capped", "weight_was_missing",
    "quote_signal", "equipment_code", "dow",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "dlat", "dlon",
]

DEFAULT_PARAMS = dict(learning_rate=0.03, num_leaves=31, min_child_samples=40, subsample=0.8,
                      subsample_freq=1, colsample_bytree=0.8, n_estimators=500)


def v2_matrix(X: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Extra columns on top of freight.features.build_features (X) and the cleaned frame (df)."""
    Z = X.copy()
    Z["inv_distance"] = 1.0 / Z["distance"]
    Z["hav"] = haversine_miles(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon).to_numpy()
    Z["dist_ratio"] = Z["distance"] / Z["hav"].clip(lower=1.0)
    Z["weight_capped"] = (Z["weight"] >= WEIGHT_CAP).astype(int)
    Z["weight_was_missing"] = df["weight_was_missing"].to_numpy()
    Z["dlat"] = Z["delivery_lat"] - Z["pickup_lat"]
    Z["dlon"] = Z["delivery_lon"] - Z["pickup_lon"]
    Z["t_idx"] = (df["date"] - T0).dt.days.to_numpy().astype(float)
    return Z


def time_design(Z: pd.DataFrame, split_mi: bool = False) -> np.ndarray:
    """[1, log market_index, days]; with split_mi the index is split into its slow level and its weekly cycle."""
    if split_mi:
        slow = np.log(Z["mi_slow"].to_numpy()); weekly = np.log(Z["mi_day"].to_numpy()) - slow
        return np.c_[np.ones(len(Z)), slow, Z["t_idx"].to_numpy(), weekly]
    return np.c_[np.ones(len(Z)), np.log(Z["mi_day"].to_numpy()), Z["t_idx"].to_numpy()]


def lane_encode(train_lane, train_val, apply_lane, global_mean, m=15.0):
    """Smoothed mean of `train_val` per lane, looked up for `apply_lane` (unseen lane -> global mean)."""
    g = pd.DataFrame({"l": train_lane, "v": train_val}).groupby("l")["v"].agg(["sum", "count"])
    enc = (g["sum"] + m * global_mean) / (g["count"] + m)
    return pd.Series(apply_lane).map(enc).fillna(global_mean).to_numpy()


class TwoStageGBM:
    name = "two_stage_gbm"

    def __init__(self, params: dict | None = None, seed: int = 42, n_seeds: int = 1, iters: int = 2,
                 thr: float = 0.30, clean_labels: bool = True, use_market: bool = True,
                 features=None, lane_te: bool = False, split_mi: bool = False):
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.seed, self.n_seeds, self.iters, self.thr = seed, n_seeds, iters, thr
        self.clean_labels, self.use_market = clean_labels, use_market
        self.features = list(features or GEO_FEATURES)
        self.lane_te, self.split_mi = lane_te, split_mi
        if lane_te and "lane_te" not in self.features:
            self.features.append("lane_te")

    def _gbm(self, seed, **kw):
        return LGBMRegressor(random_state=seed, verbose=-1, **{**self.params, **kw})

    def _add_te(self, Z, lane, resid, keep, folds_k=5):
        """Out-of-fold lane encoding of `resid` (clean rows only) -> Z['lane_te']; stores full-data table."""
        te = np.zeros(len(Z)); f = np.arange(len(Z)) % folds_k; gm = float(resid[keep].mean())
        for k in range(folds_k):
            fit_m = (f != k) & keep
            te[f == k] = lane_encode(lane[fit_m], resid[fit_m], lane[f == k], gm)
        Z["lane_te"] = te
        self.te_lane_, self.te_val_, self.te_gm_ = lane[keep], resid[keep], gm

    def stage_a(self, X, df, y):
        """Label-cleaning + market-effect estimation. Returns (keep_mask, ols_coef). Deterministic given data."""
        Z = v2_matrix(X, df).reset_index(drop=True)
        ly = np.log(np.asarray(y, float)); D = time_design(Z, self.split_mi)
        eff = np.zeros(len(Z)); keep = np.ones(len(Z), bool); b = np.zeros(D.shape[1])
        if self.clean_labels or self.use_market:
            folds = np.arange(len(Z)) % 4
            fa = [f for f in self.features if f != "lane_te"]          # stage A is geometry-only
            for _ in range(self.iters):
                yy = ly - eff
                oof = np.zeros(len(Z))
                for k in range(4):
                    m = self._gbm(self.seed, n_estimators=120, learning_rate=0.1, num_leaves=15, objective="huber", alpha=0.3)
                    m.fit(Z.loc[folds != k, fa], yy[folds != k])
                    oof[folds == k] = m.predict(Z.loc[folds == k, fa])
                if self.clean_labels:
                    keep = np.abs(yy - oof) < self.thr
                if self.use_market:
                    b = np.linalg.lstsq(D[keep], (ly - oof)[keep], rcond=None)[0]
                    eff = D @ b - b[0]
        return keep, b

    def fit(self, X, df, y, stage_a=None):
        Z = v2_matrix(X, df).reset_index(drop=True)
        ly = np.log(np.asarray(y, float)); D = time_design(Z, self.split_mi)
        lane_geo = (df["pickup"].astype(str) + ">" + df["delivery"].astype(str)).to_numpy()
        keep, b = stage_a if stage_a is not None else self.stage_a(X, df, y)
        eff = D @ b - b[0]
        self.keep_, self.coef_ = keep, b
        if self.lane_te:
            # lane effect = mean log(rate/distance) after removing the market effect, clean rows only, out-of-fold
            self._add_te(Z, lane_geo, ly - eff - np.log(Z["distance"].to_numpy()), keep)
        self.models_ = [self._gbm(self.seed + s).fit(Z.loc[keep, self.features], (ly - eff)[keep])
                        for s in range(self.n_seeds)]
        return self

    def predict(self, X, df):
        Z = v2_matrix(X, df)
        if self.lane_te:
            lane_geo = (df["pickup"].astype(str) + ">" + df["delivery"].astype(str)).to_numpy()
            Z["lane_te"] = lane_encode(self.te_lane_, self.te_val_, lane_geo, self.te_gm_)
        base = np.mean([m.predict(Z[self.features]) for m in self.models_], axis=0)
        return np.exp(base + time_design(Z, self.split_mi) @ self.coef_ - self.coef_[0])

    def oof_log_residual(self, X, df, y):
        """Diagnostic: out-of-fold log(actual/predicted) on the labelled data (not used for training)."""
        Z = v2_matrix(X, df).reset_index(drop=True)
        ly = np.log(np.asarray(y, float)); D = time_design(Z, self.split_mi)
        folds = np.arange(len(Z)) % 5; oof = np.zeros(len(Z))
        eff = D @ self.coef_ - self.coef_[0]
        for k in range(5):
            m = self._gbm(self.seed, n_estimators=300, learning_rate=0.05, objective="huber", alpha=0.3)
            m.fit(Z.loc[folds != k, self.features], (ly - eff)[folds != k])
            oof[folds == k] = m.predict(Z.loc[folds == k, self.features])
        return ly - eff - oof
