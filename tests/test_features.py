import numpy as np
import pytest

from freight.cleaning import clean, fit_reference, prepare_december
from freight.config import load_config, resolve
from freight.data import load_december, load_train, load_validation
from freight.features import FEATURE_SETS, build_features

cfg = load_config()
pytestmark = pytest.mark.skipif(not resolve(cfg, "train").exists(), reason="data/ not present")


@pytest.fixture(scope="module")
def setup():
    tr, va = load_train(cfg), load_validation(cfg)
    ref = fit_reference([tr.drop(columns="posted_rate"), va], cfg, tr)
    return tr, va, ref


def test_no_target_columns_in_features(setup):
    tr, va, ref = setup
    X = build_features(clean(tr, ref, cfg), ref)
    assert not any("posted_rate" in c or "rate" == c for c in X.columns)


def test_cleaning_removes_nans_and_negative_weights(setup):
    tr, va, ref = setup
    for df in (tr, va):
        c = clean(df, ref, cfg)
        assert c["weight"].notna().all() and (c["weight"] > 0).all()
        assert c["market_index"].notna().all()
        assert (c["distance"] == df["distance"]).all()  # distance is trusted, never altered


def test_train_validation_december_share_one_feature_definition(setup):
    tr, va, ref = setup
    Xt = build_features(clean(tr, ref, cfg), ref)
    Xv = build_features(clean(va, ref, cfg), ref)
    Xd = build_features(prepare_december(load_december(cfg), ref), ref)
    assert list(Xt.columns) == list(Xv.columns) == list(Xd.columns)
    assert np.isfinite(Xd[FEATURE_SETS["base"]].to_numpy()).all()
    assert Xd["dow"].nunique() == 7
