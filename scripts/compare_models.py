"""Step 2 - fair model comparison under the SAME expanding-window folds (Jul-Oct), with fold variance and
paired bootstrap confidence intervals, plus hyper-parameter tuning that never touches the reporting folds.

  python scripts/compare_models.py            # full run (~10 min)
  python scripts/compare_models.py --quick    # skip tuning, use stored params
"""
from __future__ import annotations
import sys, json, time, warnings, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # no-op if `pip install -e .` was run
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from freight.cleaning import clean, fit_reference
from freight.config import ROOT, load_config
from freight.data import load_train, load_validation
from freight.evaluate import metrics
from freight.features import FEATURE_SETS, build_features
from freight.models import Blend, GBMRate, HuberLinear
from freight.splits import expanding_window_folds
from freight.twostage import TwoStageGBM

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--stage", default="all", choices=["tune", "cv", "all"]); args = ap.parse_args()
cfg = load_config(); out = ROOT / cfg["paths"]["out_dir"]; seed = cfg["seed"]
tr, va = load_train(cfg), load_validation(cfg)
ref = fit_reference([tr.drop(columns="posted_rate"), va], cfg, tr)
t = clean(tr, ref, cfg).reset_index(drop=True); X = build_features(t, ref).reset_index(drop=True); y = t.posted_rate.to_numpy()
flags = pd.read_csv(out / "residual_analysis" / "extreme_flags.csv").set_index("load_id").extreme
clean_mask = (t.load_id.map(flags).to_numpy() == 0)      # rows NOT flagged as corrupted (diagnostic only)

# ---------- 1. tune hyper-parameters on EARLY folds (Apr-Jun), disjoint from the Jul-Oct reporting folds ----------
tune_folds = [{"start": s, "end": e} for s, e in [("2025-04-01", "2025-05-01"), ("2025-05-01", "2025-06-01"), ("2025-06-01", "2025-07-01")]]
param_file = out / "tuned_params.json"
if args.stage == "cv" or (args.quick and param_file.exists()):
    best_params = json.loads(param_file.read_text())
else:
    rng = np.random.default_rng(seed); space = []
    for _ in range(14):
        space.append(dict(num_leaves=int(rng.choice([7, 15, 31, 63])), min_child_samples=int(rng.choice([20, 40, 100, 200])),
                          learning_rate=float(rng.choice([0.02, 0.03, 0.05])), n_estimators=int(rng.choice([300, 500, 800])),
                          colsample_bytree=float(rng.choice([0.6, 0.8, 1.0])), reg_lambda=float(rng.choice([0.0, 1.0, 10.0]))))
    space.insert(0, {})  # default
    scores = []
    sa_cache = {st: TwoStageGBM(seed=seed).stage_a(X.iloc[a], t.iloc[a], y[a]) for st, a, b in expanding_window_folds(t, tune_folds)}
    for i, prm in enumerate(space):
        maes = []
        for st, a, b in expanding_window_folds(t, tune_folds):
            m = TwoStageGBM(params=prm, seed=seed, lane_te=True).fit(X.iloc[a], t.iloc[a], y[a], stage_a=sa_cache[st])
            p = m.predict(X.iloc[b], t.iloc[b]); keep_b = clean_mask[b]
            maes.append(np.abs(p - y[b])[keep_b].mean())
        scores.append(float(np.mean(maes))); print(f"tune {i:2d}/{len(space)-1}  MAE(uncorrupted)={scores[-1]:.2f}  {prm}", flush=True)
    best_params = space[int(np.argmin(scores))]
    param_file.write_text(json.dumps(best_params, indent=1)); print("BEST", best_params, "default score", scores[0])
    if args.stage == "tune":
        sys.exit(0)

# ---------- 2. candidates on the reporting folds ----------
gbm_v1 = dict(cfg["lgbm"], n_estimators=400, num_leaves=15, min_child_samples=100)
cands = {
    "v1 blend (Huber + LGBM-L1)  [submitted]": lambda: Blend([HuberLinear(), GBMRate(FEATURE_SETS["base"] + ["dow"], gbm_v1, seed, "log_rate", "l1")]),
    "v2a GBM geometry only (no cleaning, no market)": lambda: TwoStageGBM(seed=seed, clean_labels=False, use_market=False),
    "v2b + label cleaning": lambda: TwoStageGBM(seed=seed, clean_labels=True, use_market=False),
    "v2c + market_index & trend": lambda: TwoStageGBM(seed=seed),
    "v2d + lane target encoding  [final]": lambda: TwoStageGBM(seed=seed, lane_te=True),
    "v2e + tuned params (did not transfer)": lambda: TwoStageGBM(params=best_params, seed=seed, lane_te=True),
    "v2f + split market index (slow level / weekly cycle)": lambda: TwoStageGBM(seed=seed, lane_te=True, split_mi=True),
}
rows, preds = [], {}
for name, mk in cands.items():
    t0 = time.time()
    for start, a, b in expanding_window_folds(t, cfg["cv"]["folds"]):
        p = mk().fit(X.iloc[a], t.iloc[a], y[a]).predict(X.iloc[b], t.iloc[b])
        preds[(name, start)] = (b, p)
        mall, mcl = metrics(y[b], p), metrics(y[b][clean_mask[b]], p[clean_mask[b]])
        rows.append({"model": name, "fold": start, **{f"{k}": v for k, v in mall.items()},
                     **{f"clean_{k}": v for k, v in mcl.items()}})
    print(f"{name}: {time.time()-t0:.0f}s", flush=True)
R = pd.DataFrame(rows); R.to_csv(out / "cv_v2_results.csv", index=False)
cols = ["MAE", "RMSE", "MAPE_%", "MedAPE_%", "R2", "clean_MAE", "clean_MAPE_%", "clean_MedAPE_%"]
S = R.groupby("model", sort=False)[cols].mean(); S_sd = R.groupby("model", sort=False)[["MAE", "clean_MAE", "MAPE_%"]].std().add_suffix("_foldsd")
S = S.join(S_sd); S.to_csv(out / "cv_v2_summary.csv"); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\n", S.round(2).to_string())

# ---------- 3. paired bootstrap over test DAYS: improvement of each model vs submitted v1 ----------
base = list(cands)[0]; rng = np.random.default_rng(1); B = 600; ci_rows = []
def stat_arrays(name, which):
    e, d, ok = [], [], []
    for start, a, b in expanding_window_folds(t, cfg["cv"]["folds"]):
        idx, p = preds[(name, start)]
        mask = np.ones(len(idx), bool) if which == "all" else clean_mask[idx]
        e.append(np.abs(p - y[idx])[mask]); d.append(t.date.iloc[idx].to_numpy()[mask])
    return np.concatenate(e), np.concatenate(d)
for which in ("all", "uncorrupted"):
    eb, db = stat_arrays(base, which); days = np.unique(db)
    for name in list(cands)[1:]:
        en, dn = stat_arrays(name, which); assert (db == dn).all()
        ix = {d: i for i, d in enumerate(days)}
        def per_day(e, d):
            S = np.zeros(len(days)); C = np.zeros(len(days)); np.add.at(S, [ix[v] for v in d], e); np.add.at(C, [ix[v] for v in d], 1); return S, C
        (Sb, Cb), (Sn, Cn) = per_day(eb, db), per_day(en, dn)
        diffs = []
        for _ in range(B):
            smp = rng.integers(0, len(days), len(days))
            diffs.append(Sn[smp].sum() / Cn[smp].sum() - Sb[smp].sum() / Cb[smp].sum())
        d0 = en.mean() - eb.mean()
        ci_rows.append({"rows": which, "model": name, "MAE_diff_vs_v1": d0, "ci_lo": np.percentile(diffs, 2.5), "ci_hi": np.percentile(diffs, 97.5)})
CI = pd.DataFrame(ci_rows); CI.to_csv(out / "cv_v2_paired_bootstrap.csv", index=False); print("\n", CI.round(2).to_string())
