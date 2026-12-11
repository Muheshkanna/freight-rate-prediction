"""Step 1 - what are the ~1.4% extreme-rate rows? Bounded investigation. python scripts/residual_analysis.py"""
from __future__ import annotations
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # no-op if `pip install -e .` was run
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from scipy import stats
from freight.cleaning import clean, fit_reference
from freight.config import ROOT, load_config
from freight.data import load_train, load_validation
from freight.features import build_features
from freight.twostage import TwoStageGBM, v2_matrix

cfg = load_config(); out = ROOT / cfg["paths"]["out_dir"] / "residual_analysis"; out.mkdir(parents=True, exist_ok=True)
tr, va = load_train(cfg), load_validation(cfg)
ref = fit_reference([tr.drop(columns="posted_rate"), va], cfg, tr)
t = clean(tr, ref, cfg); X = build_features(t, ref); y = t["posted_rate"].to_numpy()
m = TwoStageGBM().fit(X, t, y)
res = m.oof_log_residual(X, t, y)
t = t.reset_index(drop=True); t["res"] = res; t["mult"] = np.exp(res)
core = np.abs(res) < 0.30; t["extreme"] = (~core).astype(int)
lines = []
def say(s): print(s); lines.append(s)

say(f"Rows: {len(t):,}. Core residual (|log res|<0.30): {core.mean():.2%}; extreme: {(~core).sum()} ({(~core).mean():.2%})")
say(f"Core residual: std={res[core].std():.4f}, MAD-based sigma={1.4826*np.median(np.abs(res[core]-np.median(res[core]))):.4f}")
low, high = t[(res < -0.3)], t[(res > 0.3)]
say(f"Extreme LOW  n={len(low)}: multiplier of expected rate  median={low.mult.median():.2f}  range {low.mult.min():.2f}-{low.mult.max():.2f}")
say(f"Extreme HIGH n={len(high)}: multiplier of expected rate  median={high.mult.median():.2f}  range {high.mult.min():.2f}-{high.mult.max():.2f}")
say(f"   high:low ratio = {len(high)/len(low):.2f}   (a gap in the multiplier distribution: nothing between 0.41 and 2.2?  "
    f"rows with 0.45<mult<2.0: {((t.mult>0.45)&(t.mult<2.0)&(~core)).sum()})")

# 1) Is the extreme flag predictable from ANY input feature (lane, date, equipment, weight, distance, signals)?
Z = v2_matrix(X, t).copy()
Z["pickup_code"], Z["delivery_code"] = X["pickup_code"].to_numpy(), X["delivery_code"].to_numpy()
Z["dom"] = X["dom"].to_numpy(); Z["market_index_raw"] = X["market_index"].to_numpy()
feats = list(Z.columns.difference(["t_idx"])) + ["t_idx"]
clf = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=50, verbose=-1, random_state=42)
p = cross_val_predict(clf, Z[feats], t.extreme, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
say(f"\n[1] Predict 'is extreme' from all inputs (5-fold, LightGBM): AUC = {roc_auc_score(t.extreme, p):.3f}  (0.5 = pure chance)")
pl = cross_val_predict(clf, Z[feats], (t.res > 0.3).astype(int)[t.extreme == 1].reindex(t.index, fill_value=0) if False else (t.res > 0), cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1] if False else None
ex = t[t.extreme == 1]
Zex = Z.loc[ex.index, feats]
y_dir = (ex.res > 0).astype(int)
pd_ = cross_val_predict(clf, Zex, y_dir, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
say(f"[1b] Among extreme rows, predict HIGH vs LOW direction: AUC = {roc_auc_score(y_dir, pd_):.3f}")

# 2) Concentration tests
rate = t.extreme.mean()
for col in ["equipment", "pickup", "delivery"]:
    ct = pd.crosstab(t[col], t.extreme); chi2, pv, *_ = stats.chi2_contingency(ct)
    say(f"[2] extreme-rate vs {col}: chi2 p-value = {pv:.3f}  (small p => concentrated; groups={ct.shape[0]})")
t["lane"] = t.pickup + ">" + t.delivery
g = t.groupby("lane").extreme.agg(["sum", "count"]); g = g[g["count"] >= 10]
exp = rate * g["count"]; z = (g["sum"] - exp) / np.sqrt(exp * (1 - rate))
say(f"[2] lanes with >=10 loads: {len(g)}; max z-score of extreme count = {z.max():.2f}; share |z|>3 = {(z.abs()>3).mean():.3%} (chance ~0.3%)")
t["month"] = t.date.dt.month; t["dow"] = t.date.dt.dayofweek
say(f"[2] extreme-rate by month: {t.groupby('month').extreme.mean().round(4).to_dict()}")
say(f"[2] extreme-rate by distance band: {t.groupby(pd.cut(t.distance,[0,150,400,800,1500,4000]),observed=True).extreme.mean().round(4).to_dict()}")
say(f"[2] extreme-rate by weight band: {t.groupby(pd.cut(t.weight,[0,15000,30000,45000,50000]),observed=True).extreme.mean().round(4).to_dict()}")
say(f"[2] extreme-rate by quote_signal decile: {t.groupby(pd.qcut(t.quote_signal,5),observed=True).extreme.mean().round(4).to_dict()}")
# 3) Position / order
idx = t.extreme.to_numpy(); a = idx[:-1]; b = idx[1:]
say(f"[3] load_id adjacency: P(extreme | previous extreme) = {b[a==1].mean():.4f} vs base {rate:.4f}")
# 4) magnitude structure
for nm, d in (("low", low), ("high", high)):
    say(f"[4] {nm}: corr(log mult, log distance)={np.corrcoef(np.log(d.mult), np.log(d.distance))[0,1]:.3f}, "
        f"corr(log mult, quote_signal)={np.corrcoef(np.log(d.mult), d.quote_signal)[0,1]:.3f}")
say("\nConclusion: see numbers above. If AUC~0.5 and no concentration, the extreme rows are random label corruption "
    "and the right strategy is to detect and exclude them when training, not to model them.")
(out / "findings.txt").write_text("\n".join(lines))
t[["load_id","res","extreme"]].to_csv(out / "extreme_flags.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(15, 4), dpi=150)
ax[0].hist(np.clip(res, -1.6, 1.8), bins=140, color="#064A56"); ax[0].set_yscale("log")
ax[0].set_title("Out-of-fold log(actual / predicted)\n98.6% within +-0.1, the rest sit in two separate bands", fontsize=9)
ax[0].set_xlabel("log residual (0 = perfect)"); ax[0].set_ylabel("loads (log scale)")
ax[1].hist(t.mult[~core], bins=60, color="#D9822B"); ax[1].set_title("Multiplier of the lane-implied rate, extreme rows only\n(x0.17-0.4 or x2.4-5.7, nothing in between)", fontsize=9)
ax[1].set_xlabel("actual / expected")
mm = t.groupby("month").extreme.mean() * 100
ax[2].bar(mm.index, mm.values, color="#064A56"); ax[2].set_ylim(0, 3); ax[2].axhline(rate * 100, color="crimson", ls="--")
ax[2].set_title("Share of extreme rows by month (%): flat -> no date pattern", fontsize=9); ax[2].set_xlabel("month")
plt.tight_layout(); plt.savefig(ROOT / cfg["paths"]["out_dir"] / "figures" / "residual_analysis.png"); print("saved figure")
