# Freight Rate Prediction

Predicts the posted rate (USD) of a truckload from lane, distance, weight, equipment and date.
Built for the Spotter ML Engineer assessment (`Freight_Rate_ML_Assessment.pdf`).

## Headline result (time-based CV: 4 expanding-window folds, Jul-Oct 2025)

The final model is a **two-stage gradient-boosting model** that (1) detects and excludes randomly corrupted training labels,
(2) estimates a market-level effect from `market_index` plus a slow drift, and (3) fits LightGBM on lane geometry with an
out-of-fold lane encoding.

| Model | MAE ($) ± std over folds | MAPE | MAE, uncorrupted rows | MAPE, uncorrupted rows | MAE change vs earlier blend (95% CI) |
|---|---|---|---|---|---|
| v1 blend (Huber + LGBM-L1) (earlier submission) | 115.5 ± 10.3 | 5.21% | 61.7 | 2.83% | - |
| v2a GBM geometry only (no cleaning, no market) | 118.2 ± 18.0 | 5.23% | 64.5 | 2.86% | +2.6 (-0.6 to +6.5) |
| v2b + label cleaning | 107.0 ± 24.8 | 4.68% | 53.2 | 2.31% | -8.5 (-13.3 to -3.6) |
| v2c + market_index & trend | 104.6 ± 10.8 | 4.56% | 50.7 | 2.16% | -10.9 (-14.6 to -6.8) |
| **v2d + lane target encoding** | **104.2** ± 10.5 | 4.54% | 50.3 | 2.14% | -11.3 (-14.9 to -7.7) |
| v2e + tuned params (did not transfer) | 115.4 ± 9.9 | 5.15% | 61.7 | 2.74% | -0.2 (-4.1 to +4.2) |
| v2f + split market index (slow level / weekly cycle) | 104.9 ± 11.1 | 4.59% | 51.1 | 2.20% | -10.6 (-14.0 to -6.8) |
| Naive lane rate-per-mile × distance | 190.9 | 8.23% | - | - | - |

*"Uncorrupted rows"* excludes the ~1.4% of loads whose rate is randomly corrupted (see below); no model can predict those.
CIs are paired bootstraps over test days. Sep-Oct holdout (trained on Jan-Aug), final model: MAE $98, MAPE 4.3%, median APE 1.5%.

## What the data turned out to contain

* **~1.4% of training rates are randomly corrupted**: x≈0.29 or x≈3.33 of the lane rate, equal numbers, nothing in between.
  A classifier on every input feature predicts them with AUC 0.501 (chance), so they are noise, not structure (`scripts/residual_analysis.py`,
  `outputs/residual_analysis/findings.txt`). They are detected out-of-fold and excluded from fitting; this also explains why RMSE is ~5x MAE for every model.
* With those rows removed, **`market_index` is useful** (it looked useless while they were in the data): market_index and a slow drift explain ~73% of the
  daily variation in the rate level. `market_index` also carries a strong weekly cycle (±9%, Thursday peak, Sunday trough).
* `validation.csv` is Nov-Dec 2025, entirely after training, so everything is validated chronologically.

## Setup and run

```bash
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt                          # or: pip install -e ".[dev]"
# put the 4 assessment CSVs in data/ with these names:
#   train_test.csv  validation.csv  validation_predictions_template.csv  december_chart_inputs.csv
bash scripts/run_all.sh        # train -> predict -> run score.py   (~1 minute)
python -m pytest -q            # 13 tests
```

Reproduce the analysis, comparisons, figures and report (about 5 minutes):

```bash
bash scripts/run_analysis.sh   # residual analysis -> model comparison -> figures -> report.docx
```

Outputs (in `outputs/`): `validation_predictions.csv` (12,000 rows, `load_id,predicted_rate`), `december_chart_inputs.csv` (completed),
`scorer_results/candidate_december.png`, CV tables (`cv_*.csv`), `residual_analysis/`, `figures/`.
The pipeline is deterministic (seed in `config.yaml`).

> The CSVs are the employer's assessment data and are git-ignored; copy them into `data/`.

## Validation and split design

`train_test.csv` covers 2025-01-01 to 2025-10-31; `validation.csv` covers 2025-11-01 to 2025-12-31, **entirely after** training. Therefore:
expanding-window time folds (train before month M, test month M, for Jul/Aug/Sep/Oct), a Sep-Oct holdout, and hyper-parameter tuning on
**earlier** folds (Apr-Jun) so the reporting folds carry no tuning selection bias. `tests/test_splits.py` asserts no training date is later than a test date.
Label cleaning and the market/trend regression are re-fitted inside each training window.

## Data-quality findings and handling

| Issue | Size (train / val) | Handling |
|---|---|---|
| Corrupted `posted_rate` | 677 rows (1.41%) | detected out-of-fold, excluded from fitting |
| `weight` negative (sign error) | 292 / 145 | absolute value |
| `weight` missing | 300 / 165 | equipment median + flag |
| `weight` capped at 47,500 | 1,191 / 297 | kept + flag |
| `market_index` missing | 374 / 249 | that day's mean index |
| lat/lon vs `distance` mismatch | ~1,500 rows | `distance` trusted; coordinates only as smooth geography |
| unseen cities in validation | 8 cities, 1,447 rows | no city IDs used; lane encoding falls back to global mean |

## Modelling decisions

* **Target:** `log(posted_rate)`; predictions exponentiated.
* **Stage A:** robust (Huber) out-of-fold GBM → flags corrupted labels (|log residual| > 0.30) and, with an OLS on `[log market_index, days]`, estimates the market effect.
* **Stage B:** LightGBM (5 seeds in the final fit) on log-rate minus the market effect; features: distance (+inverse, log), great-circle distance and ratio, weight (+ flags), equipment, weekday, coordinates, `quote_signal`, lane encoding.
* **Negative results (kept in the repo):** parameters tuned on Apr-Jun folds did not transfer to Jul-Oct; splitting `market_index` into slow level + weekly cycle did not help; holiday/day-of-month/city-code features did not help (earlier experiments in `experiments/`).

## December chart

Fixed lane (Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb). `market_index` and `quote_signal` are not supplied, so each is set to that day's average over
`validation.csv`. The forecast averages ~$836 and varies ~3% (weekly market cycle + weekday + small drift); `outputs/figures/december_decomposition.png` shows the
components and an 80% prediction interval (about -1% to +4%).

## Layout

```
config.yaml            seed, paths, CV folds, hyper-parameters
src/freight/           data, cleaning, features, splits, models, twostage (final model), evaluate, predict
scripts/               train.py, predict.py, run_all.sh | residual_analysis.py, compare_models.py, make_figures*.py, make_report.py, run_analysis.sh
tests/                 splits, features, output format, two-stage model (13 tests)
experiments/           model_selection_experiments.py (earlier comparisons)
outputs/               predictions, scorer chart, CV tables, figures
reports/               Freight_Rate_Report.docx / .pdf
score.py               provided scorer, unmodified
```
