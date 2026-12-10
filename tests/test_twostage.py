import numpy as np
import pandas as pd
import pytest

from freight.cleaning import clean, fit_reference
from freight.config import load_config, resolve
from freight.data import load_train, load_validation
from freight.features import build_features
from freight.twostage import TwoStageGBM, lane_encode

cfg = load_config()
pytestmark = pytest.mark.skipif(not resolve(cfg, "train").exists(), reason="data/ not present")


@pytest.fixture(scope="module")
def fitted():
    tr, va = load_train(cfg), load_validation(cfg)
    ref = fit_reference([tr.drop(columns="posted_rate"), va], cfg, tr)
    t = clean(tr, ref, cfg).reset_index(drop=True).iloc[:20000]
    X = build_features(t, ref).reset_index(drop=True)
    y = t.posted_rate.to_numpy()
    return TwoStageGBM(seed=1, lane_te=True).fit(X, t, y), X, t, y


def test_corrupted_label_rate_is_about_one_percent(fitted):
    m, *_ = fitted
    dropped = 1 - m.keep_.mean()
    assert 0.008 < dropped < 0.02          # ~1.4% random corruption (x0.3 / x3.3)


def test_market_effect_has_expected_sign(fitted):
    m, *_ = fitted
    assert m.coef_[1] > 0                   # higher market index -> higher rates
    assert m.coef_[2] > 0                   # slow upward drift over 2025


def test_predictions_positive_and_deterministic(fitted):
    m, X, t, y = fitted
    p1, p2 = m.predict(X.iloc[:500], t.iloc[:500]), m.predict(X.iloc[:500], t.iloc[:500])
    assert (p1 > 0).all() and np.allclose(p1, p2)


def test_unseen_lane_falls_back_to_global_mean():
    enc = lane_encode(np.array(["a", "a", "b"]), np.array([1.0, 1.0, 3.0]), np.array(["zzz"]), 2.0)
    assert enc[0] == 2.0


def test_lane_encoding_is_shrunk_toward_global_mean():
    enc = lane_encode(np.array(["a"]), np.array([10.0]), np.array(["a"]), 0.0, m=15.0)
    assert 0 < enc[0] < 10.0                # one observation must not dominate
