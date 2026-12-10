import pandas as pd
import pytest

from freight.config import ROOT, load_config

cfg = load_config()
OUT = ROOT / cfg["paths"]["out_dir"]


@pytest.mark.skipif(not (OUT / "validation_predictions.csv").exists(), reason="run scripts/run_all.sh first")
def test_validation_predictions_match_template():
    p = pd.read_csv(OUT / "validation_predictions.csv")
    tpl = pd.read_csv(ROOT / cfg["paths"]["template"])
    assert list(p.columns) == ["load_id", "predicted_rate"]
    assert len(p) == 12_000
    assert p["load_id"].tolist() == tpl["load_id"].tolist()
    assert p["predicted_rate"].notna().all() and (p["predicted_rate"] > 0).all()


@pytest.mark.skipif(not (OUT / "december_chart_inputs.csv").exists(), reason="run scripts/run_all.sh first")
def test_december_predictions():
    d = pd.read_csv(OUT / "december_chart_inputs.csv")
    assert len(d) == 31 and d["date"].is_unique
    assert d["predicted_rate"].notna().all() and (d["predicted_rate"] > 0).all()
    assert d["predicted_rate"].nunique() > 1  # not a flat line
