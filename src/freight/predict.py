from __future__ import annotations

import numpy as np
import pandas as pd

from .cleaning import clean, prepare_december
from .features import build_features


def predict_validation(model, va: pd.DataFrame, ref: dict, cfg: dict, template: pd.DataFrame) -> pd.DataFrame:
    vc = clean(va, ref, cfg)
    pred = model.predict(build_features(vc, ref), vc)
    out = pd.DataFrame({"load_id": va["load_id"].to_numpy(), "predicted_rate": np.round(pred, 2)})
    out = template[["load_id"]].merge(out, on="load_id", how="left")  # keep template order
    assert out["predicted_rate"].notna().all() and (out["predicted_rate"] > 0).all()
    return out


def predict_december(model, dec: pd.DataFrame, ref: dict) -> pd.DataFrame:
    d = prepare_december(dec, ref)
    pred = model.predict(build_features(d, ref), d)
    out = dec.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out["predicted_rate"] = np.round(pred, 2)
    return out[["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]]
