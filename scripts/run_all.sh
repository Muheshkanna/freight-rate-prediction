#!/usr/bin/env bash
# One command: train -> predict -> validate with the provided scorer.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/train.py
python scripts/predict.py
python score.py --predictions outputs/validation_predictions.csv \
                --december-predictions outputs/december_chart_inputs.csv \
                --output-dir outputs/scorer_results
echo "Done. Outputs in ./outputs (validation_predictions.csv, scorer_results/candidate_december.png)"
