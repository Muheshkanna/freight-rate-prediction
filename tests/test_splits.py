import pytest

from freight.config import load_config, resolve
from freight.data import load_train, load_validation
from freight.splits import expanding_window_folds, holdout_split

cfg = load_config()
pytestmark = pytest.mark.skipif(not resolve(cfg, "train").exists(), reason="data/ not present")


def test_validation_is_strictly_after_train():
    assert load_validation(cfg)["date"].min() > load_train(cfg)["date"].max()


def test_cv_folds_never_train_on_the_future():
    t = load_train(cfg)
    n = 0
    for _, a, b in expanding_window_folds(t, cfg["cv"]["folds"]):
        assert t["date"].iloc[a].max() < t["date"].iloc[b].min()
        assert set(a).isdisjoint(b)
        n += 1
    assert n == len(cfg["cv"]["folds"])


def test_holdout_is_chronological():
    t = load_train(cfg)
    a, b = holdout_split(t, cfg["cv"]["holdout"])
    assert t["date"].iloc[a].max() < t["date"].iloc[b].min()
