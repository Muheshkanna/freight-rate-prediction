from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import CATEGORICAL, FEATURE_SETS


class LaneBaseline:
    """Naive benchmark: average rate-per-mile of the lane (fallback: equipment) x distance."""

    name = "naive_lane_rpm"

    def fit(self, X, df, y):
        d = df.assign(rpm=y / df["distance"])
        self.lane_ = d.groupby(["pickup", "delivery", "equipment"])["rpm"].mean()
        self.equip_ = d.groupby("equipment")["rpm"].mean()
        return self

    def predict(self, X, df):
        idx = pd.MultiIndex.from_arrays([df["pickup"], df["delivery"], df["equipment"]])
        rpm = pd.Series(self.lane_.reindex(idx).to_numpy(), index=df.index)
        rpm = rpm.fillna(df["equipment"].map(self.equip_))
        return (rpm * df["distance"]).to_numpy()


class GBMRate:
    """LightGBM on log-target. `target` is 'log_rate' or 'log_rpm' (rate per mile)."""

    def __init__(self, features, params: dict, seed: int, target: str = "log_rate",
                 objective: str = "regression", name: str | None = None):
        self.features, self.target = list(features), target
        self.params = dict(params)
        self.seed, self.objective = seed, objective
        self.name = name or f"lgbm_{target}"

    def _yt(self, y, X):
        return np.log(y) if self.target == "log_rate" else np.log(y / X["distance"])

    def fit(self, X, df, y):
        cat = [c for c in CATEGORICAL if c in self.features]
        self.m_ = LGBMRegressor(objective=self.objective, random_state=self.seed, verbose=-1, **self.params)
        self.m_.fit(X[self.features], self._yt(np.asarray(y, float), X), categorical_feature=cat or "auto")
        return self

    def predict(self, X, df):
        p = np.exp(self.m_.predict(X[self.features]))
        return p if self.target == "log_rate" else p * X["distance"].to_numpy()


class RidgeRate:
    """Linear benchmark on log-rate with one-hot equipment."""

    name = "ridge_log_rate"

    def __init__(self, features, alpha: float = 1.0):
        self.features = [f for f in features if f not in ("pickup_code", "delivery_code")]
        self.alpha = alpha

    def _design(self, X):
        Z = X[self.features].copy()
        Z = Z.drop(columns=["equipment_code"], errors="ignore")
        for k in (1, 2):
            Z[f"eq_{k}"] = (X["equipment_code"] == k).astype(float)
        Z["log_distance_sq"] = X["log_distance"] ** 2
        return Z

    def fit(self, X, df, y):
        self.m_ = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
        self.m_.fit(self._design(X), np.log(np.asarray(y, float)))
        return self

    def predict(self, X, df):
        return np.exp(self.m_.predict(self._design(X)))


def feature_columns(name: str) -> list[str]:
    return FEATURE_SETS[name]


class HuberLinear:
    """Final linear model: Huber loss on log(rate).

    Features: log-distance (+ squared term), weight, equipment dummies,
    equipment x log-distance interactions and day-of-week dummies. Huber loss keeps the ~1.1% of loads
    with extreme rate-per-mile (noise in both tails) from dragging the fit.
    """

    name = "huber_linear_log_rate"

    def __init__(self, features=("log_distance", "weight"), epsilon: float = 1.35, alpha: float = 1e-3):
        self.features, self.epsilon, self.alpha = list(features), epsilon, alpha

    def _design(self, X):
        Z = X[self.features].copy()
        for k in (1, 2):
            Z[f"eq{k}"] = (X["equipment_code"] == k).astype(float)
            Z[f"ld_eq{k}"] = X["log_distance"] * Z[f"eq{k}"]
        Z["ld2"] = X["log_distance"] ** 2
        for d in range(1, 7):  # day-of-week effect (~+-1%), Monday is the reference
            Z[f"dow{d}"] = (X["dow"] == d).astype(float)
        return Z

    def fit(self, X, df, y):
        Z = self._design(X)
        self.mu_, self.sd_ = Z.mean(), Z.std().replace(0, 1)
        self.m_ = HuberRegressor(epsilon=self.epsilon, alpha=self.alpha, max_iter=500)
        self.m_.fit((Z - self.mu_) / self.sd_, np.log(np.asarray(y, float)))
        return self

    def predict(self, X, df):
        Z = (self._design(X) - self.mu_) / self.sd_
        return np.exp(self.m_.predict(Z))


class Blend:
    """Geometric mean of several models' predictions (average in log space)."""

    def __init__(self, models, name="blend_huber_lgbm"):
        self.models, self.name = list(models), name

    def fit(self, X, df, y):
        for m in self.models:
            m.fit(X, df, y)
        return self

    def predict(self, X, df):
        return np.exp(np.mean([np.log(m.predict(X, df)) for m in self.models], axis=0))
