from __future__ import annotations

import numpy as np
import pandas as pd


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    ape = np.abs(err) / y_true
    ss_res, ss_tot = (err ** 2).sum(), ((y_true - y_true.mean()) ** 2).sum()
    return {
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "MAPE_%": float(100 * ape.mean()),
        "MedAPE_%": float(100 * np.median(ape)),
        "R2": float(1 - ss_res / ss_tot),
    }


def by_segment(df: pd.DataFrame, y_true, y_pred, col: str) -> pd.DataFrame:
    tmp = pd.DataFrame({"seg": df[col].to_numpy(), "y": np.asarray(y_true, float), "p": np.asarray(y_pred, float)})
    rows = []
    for seg, g in tmp.groupby("seg"):
        m = metrics(g["y"], g["p"])
        m[col] = seg
        m["n"] = len(g)
        rows.append(m)
    return pd.DataFrame(rows).set_index(col)
