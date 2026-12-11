"""Time-based CV, model selection, final fit. Usage: python scripts/train.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # no-op if `pip install -e .` was run

import joblib
import numpy as np
import pandas as pd

from freight.cleaning import clean, fit_reference
from freight.config import ROOT, load_config
from freight.data import load_train, load_validation
from freight.evaluate import by_segment, metrics
from freight.features import FEATURE_SETS, build_features
from freight.models import Blend, GBMRate, HuberLinear, LaneBaseline, RidgeRate
from freight.splits import expanding_window_folds, holdout_split
from freight.twostage import TwoStageGBM


def main():
    cfg = load_config()
    seed = cfg["seed"]
    np.random.seed(seed)
    out = ROOT / cfg["paths"]["out_dir"]
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (ROOT / cfg["paths"]["model_dir"]).mkdir(exist_ok=True)

    tr, va = load_train(cfg), load_validation(cfg)
    ref = fit_reference([tr.drop(columns="posted_rate"), va], cfg, tr)
    t = clean(tr, ref, cfg, verbose=True)
    pd.Series(t.attrs["cleaning_log"]).to_csv(out / "cleaning_log.csv", header=["rows_fixed"])
    X, y = build_features(t, ref), t["posted_rate"].to_numpy()

    gbm_params = dict(cfg["lgbm"], n_estimators=400, num_leaves=15, min_child_samples=100)
    candidates = {
        "naive_lane_rpm": lambda: LaneBaseline(),
        "ridge_log_rate": lambda: RidgeRate(FEATURE_SETS["base"]),
        "lgbm_l1_log_rate": lambda: GBMRate(FEATURE_SETS["base"] + ["dow"], gbm_params, seed, "log_rate", "l1"),
        "huber_linear": lambda: HuberLinear(),
        "two_stage_gbm_lane_te": lambda: TwoStageGBM(seed=seed, lane_te=True),   # v2: label cleaning + market/trend + lane encoding
        "blend_huber_lgbm": lambda: Blend([HuberLinear(), GBMRate(FEATURE_SETS["base"] + ["dow"], gbm_params, seed, "log_rate", "l1")]),
    }

    rows = []
    for name, mk in candidates.items():
        for start, a, b in expanding_window_folds(t, cfg["cv"]["folds"]):
            p = mk().fit(X.iloc[a], t.iloc[a], y[a]).predict(X.iloc[b], t.iloc[b])
            rows.append({"model": name, "fold": start, "n_test": len(b), **metrics(y[b], p)})
    cv = pd.DataFrame(rows)
    cv.to_csv(out / "cv_results.csv", index=False)
    summary = cv.groupby("model")[["MAE", "RMSE", "MAPE_%", "MedAPE_%", "R2"]].mean().sort_values("MAE")
    summary.to_csv(out / "cv_summary.csv")
    print("\nExpanding-window CV (mean of folds):\n", summary.round(3))

    best = summary.index[0]
    print(f"\nSelected model: {best}")

    # Holdout (Sep-Oct, trained on Jan-Aug) for the report: errors by segment
    a, b = holdout_split(t, cfg["holdout"] if "holdout" in cfg else cfg["cv"]["holdout"])
    m = candidates[best]().fit(X.iloc[a], t.iloc[a], y[a])
    p = m.predict(X.iloc[b], t.iloc[b])
    pd.DataFrame([metrics(y[b], p)]).to_csv(out / "holdout_metrics.csv", index=False)
    seg_df = t.iloc[b].assign(dist_band=pd.cut(t.iloc[b]["distance"], [0, 400, 800, 1500, 4000]).astype(str))
    for col in ("equipment", "dist_band"):
        by_segment(seg_df, y[b], p, col).to_csv(out / f"holdout_by_{col}.csv")
    np.save(out / "holdout_pred.npy", np.vstack([y[b], p]))

    final_factories = dict(candidates, two_stage_gbm_lane_te=lambda: TwoStageGBM(seed=seed, lane_te=True, n_seeds=5))
    final = final_factories[best]().fit(X, t, y)
    if hasattr(final, "keep_"):
        print(f"Final model: {int((~final.keep_).sum())} corrupted training labels excluded "
              f"({(~final.keep_).mean():.2%}); market/trend coef (log_mi, per-day) = {final.coef_[1]:.4f}, {final.coef_[2]:.6f}")
    joblib.dump({"model": final, "ref": ref, "name": best}, ROOT / cfg["paths"]["model_dir"] / "final_model.joblib")
    print("Saved models/final_model.joblib")


if __name__ == "__main__":
    main()
