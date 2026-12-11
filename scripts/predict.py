"""Writes validation_predictions.csv and the completed December file. Usage: python scripts/predict.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # no-op if `pip install -e .` was run

import joblib

from freight.config import ROOT, load_config
from freight.data import load_december, load_template, load_validation
from freight.predict import predict_december, predict_validation


def main():
    cfg = load_config()
    art = joblib.load(ROOT / cfg["paths"]["model_dir"] / "final_model.joblib")
    model, ref = art["model"], art["ref"]
    out = ROOT / cfg["paths"]["out_dir"]
    out.mkdir(parents=True, exist_ok=True)

    v = predict_validation(model, load_validation(cfg), ref, cfg, load_template(cfg))
    v.to_csv(out / "validation_predictions.csv", index=False)
    d = predict_december(model, load_december(cfg), ref)
    d.to_csv(out / "december_chart_inputs.csv", index=False)
    print(f"model={art['name']}  validation rows={len(v):,}  december rows={len(d)}")
    print(v["predicted_rate"].describe().round(1).to_dict())
    print(d[["date", "predicted_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
