"""Figures for the report. Usage: python scripts/make_figures.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # no-op if `pip install -e .` was run

import pandas as pd

from freight.config import ROOT, load_config
from freight.data import load_train, load_validation
from freight.plots import plot_cv_summary, plot_monthly_rpm, plot_split_timeline


def main():
    cfg = load_config()
    fig = ROOT / cfg["paths"]["out_dir"] / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    tr, va = load_train(cfg), load_validation(cfg)
    plot_split_timeline(tr, va, cfg["cv"]["folds"], fig / "split_timeline.png")
    plot_cv_summary(pd.read_csv(ROOT / cfg["paths"]["out_dir"] / "cv_summary.csv", index_col=0), fig / "cv_summary.png")
    plot_monthly_rpm(tr, fig / "monthly_rpm.png")
    print("figures written to", fig)


if __name__ == "__main__":
    main()
