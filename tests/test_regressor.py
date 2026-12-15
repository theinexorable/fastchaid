"""The public regressor."""

import numpy as np
import pytest

from fastchaid import CHAIDRegressor


def data(seed=0, n=3000):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.integers(0, 5, n), rng.normal(size=n)]).astype(float)
    y = (X[:, 0] >= 3) * 2.0 + X[:, 1] + rng.normal(0, 0.5, n)
    return X, y


def test_fit_predict_score():
    X, y = data()
    reg = CHAIDRegressor().fit(X, y)
    pred = reg.predict(X)
    assert pred.shape == y.shape
    assert reg.score(X, y) > 0.6
    leaves = reg.apply(X)
    for leaf in np.unique(leaves):
        assert pred[leaves == leaf][0] == pytest.approx(y[reg.tree_.feature[leaves] < 0][
            leaves[reg.tree_.feature[leaves] < 0] == leaf].mean())
    assert "mean=" in reg.to_text()


def test_weights():
    X, y = data(1, n=1500)
    w = np.random.default_rng(0).integers(0, 3, len(y))
    a = CHAIDRegressor().fit(X, y, sample_weight=w)
    b = CHAIDRegressor().fit(np.repeat(X, w, axis=0), np.repeat(y, w))
    np.testing.assert_array_equal(a.tree_.feature, b.tree_.feature)
    np.testing.assert_allclose(a.predict(X), b.predict(X), rtol=1e-12)
    cw = np.random.default_rng(1).uniform(0.5, 2, len(y))
    c = CHAIDRegressor().fit(X, y, case_weight=cw)
    assert c.tree_.mean[0] == pytest.approx(np.average(y, weights=cw))


def test_missing_and_bad_targets():
    X, y = data(2)
    y2 = y.copy()
    y2[:50] = np.nan
    reg = CHAIDRegressor().fit(X, y2)
    assert reg.tree_.n_node_samples[0] == len(y) - 50
    y2[0] = np.inf
    with pytest.raises(ValueError, match="infinity"):
        CHAIDRegressor().fit(X, y2)
    with pytest.raises(TypeError):
        CHAIDRegressor().fit(X, np.array(["a"] * len(y)))


def test_exhaustive_and_spss():
    X, y = data(3)
    for kw in (dict(method="exhaustive"), dict(compat="spss"),
               dict(resplit=True, alpha_merge=0.1, alpha_split_merge=0.05)):
        assert CHAIDRegressor(**kw).fit(X, y).score(X, y) > 0.6


def test_no_classifier_parameters():
    assert "chi2" not in CHAIDRegressor().get_params()
    with pytest.raises(TypeError):
        CHAIDRegressor(target="nominal")
