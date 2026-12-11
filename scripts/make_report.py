"""Builds reports/Freight_Rate_Report.docx from saved outputs. Usage: python scripts/make_report.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # no-op if `pip install -e .` was run

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from freight.config import ROOT, load_config

cfg = load_config()
OUT = ROOT / cfg["paths"]["out_dir"]
cv = pd.read_csv(OUT / "cv_summary.csv", index_col=0)
hold = pd.read_csv(OUT / "holdout_metrics.csv").iloc[0]
by_eq = pd.read_csv(OUT / "holdout_by_equipment.csv", index_col=0)
by_dist = pd.read_csv(OUT / "holdout_by_dist_band.csv", index_col=0)
dec = pd.read_csv(OUT / "december_chart_inputs.csv")

doc = Document()
for s in doc.sections:
    s.left_margin = s.right_margin = Inches(0.9)
    s.top_margin = s.bottom_margin = Inches(0.8)
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(10.5)
TEAL = RGBColor(0x06, 0x4A, 0x56)


def h(text, lvl=1):
    p = doc.add_heading(text, lvl)
    for r in p.runs:
        r.font.color.rgb, r.font.name = TEAL, "Calibri"
    return p


def para(text, bold_lead=None, size=None):
    p = doc.add_paragraph()
    if bold_lead:
        p.add_run(bold_lead).bold = True
    r = p.add_run(text)
    if size:
        r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(4)
    return p


def bullet(text, lead=None):
    p = doc.add_paragraph(style="List Bullet")
    if lead:
        p.add_run(lead).bold = True
    p.add_run(text)
    p.paragraph_format.space_after = Pt(1)


def table(rows, header, widths=None, bold_last=False):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    for i, c in enumerate(header):
        t.rows[0].cells[i].text = c
    for ri, r in enumerate(rows):
        cells = t.add_row().cells
        for i, c in enumerate(r):
            cells[i].text = str(c)
            if bold_last and ri == len(rows) - 1:
                for run in cells[i].paragraphs[0].runs:
                    run.bold = True
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(9)
    if widths:
        t.autofit = False
        for i, w in enumerate(widths):
            t.columns[i].width = Inches(w)
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    for row in t.rows[:-1]:  # keep the whole table on one page
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def pic(path, w):
    doc.add_picture(str(path), width=Inches(w))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER



title = doc.add_heading("Freight Rate Prediction: Validation, Split Approach and December Forecast", 0)
for r in title.runs:
    r.font.size, r.font.color.rgb, r.font.name = Pt(20), TEAL, "Calibri"

v2 = pd.read_csv(OUT / "cv_v2_summary.csv", index_col=0)
ci = pd.read_csv(OUT / "cv_v2_paired_bootstrap.csv"); ci = ci[ci.rows == "all"].set_index("model")
fin_name = [n for n in v2.index if "[final]" in n][0]; v1_name = [n for n in v2.index if n.startswith("v1")][0]
F, V1 = v2.loc[fin_name], v2.loc[v1_name]; cF = ci.loc[fin_name]
naive = cv.loc["naive_lane_rpm"]
fig = OUT / "figures"; dd = pd.read_csv(OUT / "december_decomposition.csv")

h("1. Summary")
para(f"I predict each load's posted rate with a two-stage gradient-boosting model. Stage A finds and removes the ~1.4% of training rows whose rate "
     f"is randomly corrupted (about x0.3 or x3.3 of the lane rate) and estimates a market-level effect (market_index plus a slow drift). Stage B fits a "
     f"LightGBM model on lane geometry, weight, equipment, weekday and an out-of-fold lane encoding. On four expanding-window time folds (Jul-Oct 2025) "
     f"it reaches an MAE of ${F['MAE']:.0f} ({F['MAPE_%']:.1f}% MAPE), against ${V1['MAE']:.0f} ({V1['MAPE_%']:.1f}%) for my earlier Huber+LightGBM blend and "
     f"${naive['MAE']:.0f} for a naive lane rate-per-mile benchmark. The improvement over the earlier blend is ${-cF['MAE_diff_vs_v1']:.1f} MAE "
     f"(95% paired-bootstrap CI ${-cF['ci_hi']:.1f} to ${-cF['ci_lo']:.1f}). On loads whose rate is not corrupted, error is {F['clean_MAPE_%']:.1f}% MAPE. "
     f"Spotter computes the official validation metrics; the figures here are my own out-of-time estimates.")

h("2. Data split and validation approach")
para("train_test.csv covers 1 Jan to 31 Oct 2025. validation.csv (the 12,000 loads to predict) covers 1 Nov to 31 Dec 2025, entirely after the training "
     "period. The task is a forecast, so I validate like a forecast.")
pic(fig / "split_timeline.png", 6.0)
bullet(" Random K-fold would mix future and past loads and overstate accuracy. It is never used.", "No random split.")
bullet(" Four expanding-window folds: train on everything before month M, test on month M, for M = Jul, Aug, Sep, Oct. A unit test asserts that no training date is later than a test date.", "Time-series CV.")
bullet(" A Sep-Oct holdout (trained on Jan-Aug) is the closest analogue to the two-month-ahead Nov-Dec task and is used for the error tables.", "Holdout.")
bullet(" Hyper-parameters were tuned only on earlier folds (Apr, May, Jun), disjoint from the Jul-Oct reporting folds, so the reported numbers carry no tuning selection bias. "
       "Every comparison reports the std across folds and a paired bootstrap over test days.", "Honest comparison.")
bullet(" The label-cleaning step and the market/trend regression are re-fitted inside every training window; reference tables use input features only. No feature is computed from posted_rate "
       "on the test side. quote_signal is not a leak (correlation with rate about -0.04).", "No leakage.")

h("3. Data-quality findings")
table([["Corrupted target (posted_rate)", "677 train rows (1.41%)", "Detected with an out-of-fold robust model; excluded from fitting (section 4)"],
       ["weight negative (sign error)", "292 / 145", "absolute value"],
       ["weight missing", "300 / 165", "equipment median + missing-flag feature"],
       ["weight capped at 47,500", "1,191 / 297", "kept (valid cap) + capped-flag feature"],
       ["market_index missing", "374 / 249", "that day's mean index"],
       ["market_index weekly cycle", "all rows", "about +-9% within a week (Thu peak, Sun trough), same in train and validation; handled as a regressor"],
       ["lat/lon vs distance mismatch", "about 1,500 train rows", "distance trusted (consistent within a lane); coordinates used only as smooth geography"],
       ["unseen cities in validation", "8 cities, 1,447 rows", "no city identifiers used; geography + lane encoding fall back to global mean"],
       ["duplicates", "0", "none needed"]], ["Issue", "Rows (train / validation)", "Handling"], widths=[1.9, 1.6, 3.2])

h("4. The extreme-rate rows (investigated, not just counted)")
para("About 1.4% of loads have a rate far from what their lane implies. I analysed them with out-of-fold residuals (scripts/residual_analysis.py):")
pic(fig / "residual_analysis.png", 6.6)
bullet(" They sit in two clean bands, 337 rows at about x0.29 and 340 rows at about x3.33 of the expected rate, with nothing between x0.44 and x2.2.", "Structure.")
bullet(" A LightGBM classifier given every input (lane, date, equipment, weight, distance, quote_signal, market_index) separates them from normal rows with AUC 0.501, i.e. chance. "
       "Direction (high vs low) is also unpredictable (AUC 0.48). The rate is flat across months and load order, and not concentrated in an equipment type or city.", "Not predictable.")
bullet(" They are random label corruption. The right treatment is to detect and exclude them when fitting, not to model them. They also explain why RMSE is about 5x MAE for every model: "
       "no model can predict them. The core noise around the fitted rate is about 2% (sigma 0.021 in log terms).", "Consequence.")
bullet(" Leaving them in training had hidden real signal: with corrupted rows present, market_index looked useless (my earlier version rejected it). With them removed, "
       "market_index plus a slow drift explains about 73% of the day-to-day variation in the rate level.", "Why this matters.")

h("5. Model, and what each step buys")
pic(fig / "ablation_ladder.png", 6.6)
rows = []
for n in v2.index:
    r = v2.loc[n]; rows.append([n.replace("[submitted]", "(earlier)").replace("  [final]", " (final)"), f"{r['MAE']:.1f} +- {r['MAE_foldsd']:.1f}", f"{r['MAPE_%']:.2f}%", f"{r['clean_MAE']:.1f}", f"{r['clean_MAPE_%']:.2f}%"])
rows.append(["Naive lane rate/mile x distance", f"{naive['MAE']:.1f}", f"{naive['MAPE_%']:.2f}%", "-", "-"])
table(rows, ["Model (mean of 4 time folds, +- std across folds)", "MAE $", "MAPE", "MAE $, uncorrupted rows", "MAPE, uncorrupted rows"], widths=[3.2, 1.0, 0.7, 1.0, 0.9])
bullet(" Log target; LightGBM on lane geometry (distance, great-circle distance and ratio, weight, equipment, weekday, coordinates, quote_signal) after subtracting the market effect.", "Stage B.")
bullet(" Out-of-fold smoothed mean of log(rate/distance) per origin-destination lane, computed on clean rows only; unseen lanes fall back to the global mean.", "Lane target encoding.")
bullet(f" Market effect: +{100*0.139:.0f}% rate per +100% of market_index (elasticity about 0.14) and about +0.6% per month drift, estimated by OLS on clean rows inside each training window.", "Market and trend.")
bullet(" Tuning the LightGBM parameters on Apr-Jun folds did not transfer to Jul-Oct (MAE $115.4, no better than the earlier blend), so I kept the defaults. "
       "Splitting market_index into its slow level and weekly cycle did not help either (MAE $104.9 vs $104.2). Both are reported rather than hidden.", "Negative results.")
bullet(" The new model beats the earlier blend in 3 of 4 folds (Aug is a near-tie, 108 vs 106) and the gain is largest in the most recent folds, which are closest to the Nov-Dec forecast.", "Consistency.")

h("6. Error analysis (Sep-Oct holdout)")
pic(fig / "error_by_distance.png", 6.2)
pic(fig / "residual_distribution.png", 6.2)
para(f"Percentage error is similar across distance bands; dollar error grows with distance. The residual bulk is tighter than before (core sigma 0.020 vs 0.034 for the earlier blend). "
     f"Holdout for the final model on all loads: MAE ${hold['MAE']:.0f}, MAPE {hold['MAPE_%']:.1f}%, median APE {hold['MedAPE_%']:.1f}%, R-squared {hold['R2']:.2f}. "
     f"R-squared and RMSE are capped by the corrupted rows, which no model can predict.")
pic(fig / "feature_importance.png", 4.6)

h("7. December forecast chart (provided score.py)")
para("Fixed inputs: Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb. Only the date changes. market_index and quote_signal are not supplied for this chart, so each is set to that day's "
     "average over validation.csv (December values are available there as input features).")
pic(OUT / "scorer_results" / "candidate_december.png", 6.2)
pic(fig / "december_decomposition.png", 6.0)
para(f"The forecast averages ${dd.pred.mean():.0f} and moves between ${dd.pred.min():.0f} and ${dd.pred.max():.0f} ({100*(dd.pred.max()/dd.pred.min()-1):.1f}%). "
     f"The scorer's y-axis is zoomed, which exaggerates the swing visually. The pattern is explained by three components: a weekly cycle (market_index peaks mid-week and bottoms on Sunday, "
     f"and weekday adds a small effect of its own), a market level that is lower in Nov-Dec (index about 0.93 vs 0.96 in October), and a slow upward drift. "
     f"A flat-ish line is the honest answer: for a single short lane the data say the rate moves by about 3% within the week and the 80% prediction interval around each day is roughly -1% to +4%. "
     f"I did not add a holiday effect because Jan-Oct data contain no holiday-season evidence for it; this is stated as a limitation rather than invented.")
pic(fig / "december_context.png", 5.6)

h("8. Limitations")
bullet(" The validation months are further from the training data than any CV fold, and a single year cannot reveal seasonality or holiday effects for Nov-Dec.", "Extrapolation.")
bullet(" On the Sep-Oct holdout the residuals skew slightly positive (actual above predicted, median about +1%), which suggests the drift may be mildly under-estimated; the final model re-estimates it on all ten months.", "Drift.")
bullet(" About 1.4% of loads have randomly corrupted rates. If Spotter's metric includes them, RMSE/R-squared are capped for every model; MAE and MAPE are far less affected.", "Corrupted rows.")
bullet(" Feature-set decisions were made on the same Jul-Oct folds, so small differences between the last few variants are within noise; the large steps (label cleaning, market effect) are well outside the bootstrap CI.", "Selection.")
para("Code, tests and run instructions are in the GitHub repository (README). Run `bash scripts/run_all.sh` to reproduce the predictions and the scorer chart.")
doc.save(ROOT / "reports" / "Freight_Rate_Report.docx")
print("saved reports/Freight_Rate_Report.docx")
