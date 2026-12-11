"""Additional report figures: ablation ladder, per-fold comparison, error by distance band, residuals,
feature importance, December decomposition. Usage: python scripts/make_figures_v2.py"""
from __future__ import annotations
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # no-op if `pip install -e .` was run
warnings.filterwarnings("ignore")
import joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from freight.cleaning import clean, fit_reference, prepare_december
from freight.config import ROOT, load_config
from freight.data import load_december, load_train, load_validation
from freight.features import FEATURE_SETS, build_features
from freight.models import Blend, GBMRate, HuberLinear
from freight.splits import holdout_split
from freight.twostage import TwoStageGBM, v2_matrix, time_design

TEAL, GREY, ORANGE, RED = "#064A56", "#9DAFB3", "#D9822B", "#B03A2E"
cfg = load_config(); OUT = ROOT / cfg["paths"]["out_dir"]; FIG = OUT / "figures"; FIG.mkdir(exist_ok=True); seed = cfg["seed"]
def style(ax): ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#E3E9EA", lw=.8); ax.set_axisbelow(True)

# ---- 1. ablation ladder with paired-bootstrap CI --------------------------------------------------------
S = pd.read_csv(OUT / "cv_v2_summary.csv", index_col=0); CI = pd.read_csv(OUT / "cv_v2_paired_bootstrap.csv"); CI = CI[CI.rows == "all"].set_index("model")
names = [n for n in S.index if not n.startswith(("v2e", "v2f"))]
fig, ax = plt.subplots(figsize=(9, 3.9), dpi=200)
cols = [GREY] + [GREY] * 2 + [TEAL] * 2
vals = S.loc[names, "MAE"].values; sd = S.loc[names, "MAE_foldsd"].values
labels = ["v1 submitted\nHuber+LGBM", "GBM\ngeometry only", "+ drop corrupted\nlabels", "+ market index\n& trend", "+ lane target\nencoding (final)"]
bars = ax.bar(range(len(names)), vals, color=[GREY, GREY, "#5F8F99", TEAL, TEAL], yerr=sd, capsize=3, error_kw=dict(lw=1, color="#455A60"))
for i, (n, v) in enumerate(zip(names, vals)):
    t = f"${v:.0f}"
    if n in CI.index: t += f"\n({CI.loc[n,'MAE_diff_vs_v1']:+.1f}; 95% CI {CI.loc[n,'ci_lo']:+.1f} to {CI.loc[n,'ci_hi']:+.1f})"
    ax.text(i, v + sd[i] + 2, t, ha="center", fontsize=7.2)
ax.set_xticks(range(len(names))); ax.set_xticklabels(labels, fontsize=8); ax.set_ylim(0, 175); ax.set_ylabel("MAE ($), mean of 4 time folds")
ax.set_title("What each step buys (error bars = std across the 4 folds; CI = paired bootstrap vs v1)", loc="left", fontsize=10, fontweight="bold"); style(ax)
plt.tight_layout(); plt.savefig(FIG / "ablation_ladder.png"); plt.close()

# ---- data + holdout fits --------------------------------------------------------------------------------
tr, va, dec = load_train(cfg), load_validation(cfg), load_december(cfg)
ref = fit_reference([tr.drop(columns="posted_rate"), va], cfg, tr)
t = clean(tr, ref, cfg).reset_index(drop=True); X = build_features(t, ref).reset_index(drop=True); y = t.posted_rate.to_numpy()
a, b = holdout_split(t, cfg["cv"]["holdout"])
gbm_v1 = dict(cfg["lgbm"], n_estimators=400, num_leaves=15, min_child_samples=100)
v1 = Blend([HuberLinear(), GBMRate(FEATURE_SETS["base"] + ["dow"], gbm_v1, seed, "log_rate", "l1")]).fit(X.iloc[a], t.iloc[a], y[a])
v2 = TwoStageGBM(seed=seed, lane_te=True, n_seeds=3).fit(X.iloc[a], t.iloc[a], y[a])
p1, p2 = v1.predict(X.iloc[b], t.iloc[b]), v2.predict(X.iloc[b], t.iloc[b]); yb = y[b]; tb = t.iloc[b]
flags = pd.read_csv(OUT / "residual_analysis" / "extreme_flags.csv").set_index("load_id").extreme
ok = (tb.load_id.map(flags).to_numpy() == 0)

# ---- 2. error by distance band (Sep-Oct holdout) ---------------------------------------------------------
bands = pd.cut(tb.distance, [0, 400, 800, 1500, 4000], labels=["0-400", "400-800", "800-1500", "1500+"])
rows = []
for nm, p in (("v1 submitted", p1), ("v2 final", p2)):
    for bnd in bands.cat.categories:
        m = (bands == bnd).to_numpy() & ok
        rows.append({"model": nm, "band": bnd, "MAE": np.abs(p - yb)[m].mean(), "MAPE": 100 * (np.abs(p - yb) / yb)[m].mean(), "n": m.sum()})
E = pd.DataFrame(rows); E.to_csv(OUT / "holdout_v1_vs_v2_by_distance.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.5), dpi=200)
for j, (col, ttl) in enumerate((("MAPE", "MAPE (%) on uncorrupted loads"), ("MAE", "MAE ($) on uncorrupted loads"))):
    for k, (nm, c) in enumerate((("v1 submitted", GREY), ("v2 final", TEAL))):
        d = E[E.model == nm]; ax[j].bar(np.arange(4) + (k - .5) * .38, d[col], .38, color=c, label=nm)
    ax[j].set_xticks(range(4)); ax[j].set_xticklabels(E.band.unique()); ax[j].set_xlabel("distance band (miles)"); ax[j].set_title(ttl, fontsize=9, loc="left", fontweight="bold"); style(ax[j])
ax[0].legend(fontsize=8, frameon=False); plt.suptitle("Sep-Oct holdout (trained on Jan-Aug)", fontsize=9, x=.01, ha="left", y=1.0)
plt.tight_layout(); plt.savefig(FIG / "error_by_distance.png"); plt.close()

# ---- 3. residual distribution (holdout) ------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4), dpi=200)
r2 = np.log(yb / p2); r1 = np.log(yb / p1)
bins = np.linspace(-0.15, 0.15, 90)
ax[0].hist(np.clip(r1, -.15, .15), bins, alpha=.6, color=GREY, label="v1 submitted"); ax[0].hist(np.clip(r2, -.15, .15), bins, alpha=.6, color=TEAL, label="v2 final")
ax[0].set_title("Zoom on the bulk: log(actual / predicted)", fontsize=9, loc="left", fontweight="bold"); ax[0].legend(fontsize=8, frameon=False); style(ax[0])
core = np.abs(r2) < .3
ax[1].hist(np.clip(r2, -1.6, 1.8), 120, color=TEAL); ax[1].set_yscale("log")
ax[1].set_title(f"Full range (log y): {core.mean():.1%} within +-0.3; the rest are the\ncorrupted labels (random x0.3 / x3.3)", fontsize=9, loc="left", fontweight="bold"); style(ax[1])
plt.tight_layout(); plt.savefig(FIG / "residual_distribution.png"); plt.close()
print(f"holdout log-resid std (core): v1={r1[np.abs(r1)<.3].std():.4f}  v2={r2[core].std():.4f}; 80% interval of core resid: {np.quantile(r2[core],[.1,.9]).round(4)}")

# ---- 4. feature importance from the final model -----------------------------------------------------------
art = joblib.load(ROOT / cfg["paths"]["model_dir"] / "final_model.joblib"); fm = art["model"]
imp = pd.Series(np.mean([m.booster_.feature_importance("gain") for m in fm.models_], axis=0), index=fm.features); imp = (imp / imp.sum()).sort_values()
fig, ax = plt.subplots(figsize=(6.5, 4), dpi=200); ax.barh(imp.index, imp.values * 100, color=TEAL); ax.set_xlabel("share of total gain (%)"); style(ax)
ax.set_title("Final model: feature importance (stage-B GBM)", fontsize=10, loc="left", fontweight="bold"); plt.tight_layout(); plt.savefig(FIG / "feature_importance.png"); plt.close()

# ---- 5. December: decomposition + uncertainty band + historical context ------------------------------------
d = prepare_december(dec, ref); Xd = build_features(d, ref); Zd = v2_matrix(Xd, d); pred = fm.predict(Xd, d)
b0, b1, b2 = fm.coef_; mi = Zd["mi_day"].to_numpy(); tt = Zd["t_idx"].to_numpy()
mkt = b1 * (np.log(mi) - np.log(mi).mean()); trend = b2 * (tt - tt.mean()); dow_only = np.log(pred) - np.log(pred.mean()) - mkt - trend
lo, hi = np.quantile(np.log(yb[core] / p2[core]), [.1, .9])
dates = pd.to_datetime(dec.date)
lane = t[(t.pickup == "Lexington") & (t.delivery == "Fort Wayne") & (t.equipment == "Dry Van") & (t.load_id.map(flags) == 0)]
fig, ax = plt.subplots(2, 1, figsize=(9.6, 6.2), dpi=200, gridspec_kw=dict(height_ratios=[1.25, 1]))
ax[0].plot(dates, pred, color=TEAL, lw=2.4, marker="o", ms=3, label="predicted rate"); ax[0].fill_between(dates, pred * np.exp(lo), pred * np.exp(hi), color=TEAL, alpha=.12, label="80% prediction interval (uncorrupted loads)")
ax[0].set_ylabel("$ per load"); ax[0].set_title("Lexington to Fort Wayne, Dry Van: December forecast with uncertainty", fontsize=10, loc="left", fontweight="bold"); ax[0].legend(fontsize=8, frameon=False, loc="lower right"); style(ax[0])
ax[1].plot(dates, 100 * dow_only, color=ORANGE, label="day-of-week effect"); ax[1].plot(dates, 100 * mkt, color=TEAL, label="market-index effect (incl. its weekly cycle)"); ax[1].plot(dates, 100 * trend, color=GREY, label="drift (+%.1f%%/month)" % (100 * b2 * 30.4))
ax[1].axhline(0, color="#455A60", lw=.6); ax[1].set_ylabel("effect on rate (%)"); ax[1].legend(fontsize=7.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.18)); style(ax[1])
for a_ in ax: a_.tick_params(axis="x", rotation=30, labelsize=7)
plt.tight_layout(); plt.savefig(FIG / "december_decomposition.png"); plt.close()

mo = lane.groupby(lane.date.dt.to_period("M")).posted_rate.median()
fig, ax = plt.subplots(figsize=(8.6, 3.2), dpi=200)
ax.plot(mo.index.to_timestamp() + pd.Timedelta(days=14), mo.values, color=TEAL, marker="o", label="actual monthly median, this lane (Jan-Oct)")
ax.scatter([pd.Timestamp("2025-12-16")], [pred.mean()], color=ORANGE, zorder=5, s=50, label=f"December forecast (mean ${pred.mean():.0f})")
ax.set_ylabel("$ per load"); ax.legend(fontsize=8, frameon=False); style(ax); ax.set_title("Forecast in historical context", fontsize=10, loc="left", fontweight="bold")
plt.tight_layout(); plt.savefig(FIG / "december_context.png"); plt.close()
pd.DataFrame({"date": dec.date, "pred": pred.round(2), "dow_pct": (100 * dow_only).round(2), "market_pct": (100 * mkt).round(2), "drift_pct": (100 * trend).round(2)}).to_csv(OUT / "december_decomposition.csv", index=False)
print("Dec: mean %.1f range %.1f-%.1f (%.1f%%); b=[%.4f %.4f %.6f]; interval factor %.3f..%.3f; Dec market mean %.3f vs Oct %.3f" % (pred.mean(), pred.min(), pred.max(), 100 * (pred.max() / pred.min() - 1), b0, b1, b2, np.exp(lo), np.exp(hi), mi.mean(), ref["daily_market_index"]["2025-10-01":"2025-10-31"].mean()))
print("lane monthly medians:", mo.round(0).to_dict())
