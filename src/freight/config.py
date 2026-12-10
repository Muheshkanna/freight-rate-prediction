from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    cfg["root"] = ROOT
    return cfg


def resolve(cfg: dict, key: str) -> Path:
    return ROOT / cfg["paths"][key]
