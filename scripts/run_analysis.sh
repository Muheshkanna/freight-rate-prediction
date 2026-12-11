#!/usr/bin/env bash
# Reproduce analysis -> comparison -> figures -> report. Needs scripts/run_all.sh to have been run once (model + outputs).
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/residual_analysis.py
python scripts/compare_models.py --stage tune
python scripts/compare_models.py --stage cv
python scripts/make_figures.py
python scripts/make_figures_v2.py
python scripts/make_report.py
