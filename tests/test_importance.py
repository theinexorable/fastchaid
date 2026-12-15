"""Predictor importance (build step 10): CSI and the exact variance-based
importance, single trees and ensembles."""

import numpy as np
import pytest

import fastchaid.ensemble as fce
from fastchaid import CHAIDClassifier, CHAIDRegressor
from fastchaid import _importance as I
from fastchaid._compat import NotFittedError


def section_11_data(seed=0, n=10000):
    """The synthetic test of design section 11.1."""
    rng = np.random.default_rng(seed)
    strong = rng.integers(0, 2, n)
    medium = rng.normal(size=n)
    copy = 0.9 * medium + np.sqrt(1 - 0.81) * rng.normal(size=n)
    noise_many = rng.normal(size=n)
    noise_two = rng.integers(0, 2, n)
    z = 1.0 * strong + 0.8 * medium + rng.normal(0, 1, n)
    X = np.column_stack([strong, medium, copy, noise_many, noise_two]).astype(float)
    return X, (z > np.median(z)).astype(int), z


def test_csi_by_hand():
    X, y, _ = section_11_data(n=4000)
    clf = CHAIDClassifier().fit(X, y)
    t = clf.tree_
    want = np.zeros(5)
    for i in np.flatnonzero(t.feature >= 0):
        stat, df = t.split_stat("stat")[i], t.split_stat("df")[i]
        want[t.feature[i]] += max(0.0, stat - df) / len(y)
    np.testing.assert_allclose(clf.feature_importances_, want / want.sum())
    assert clf.feature_importance is clf.feature_importances_


def test_csi_continuous_by_hand():
    X, _, z = section_11_data(n=4000)
    reg = CHAIDRegressor().fit(X, z)
    t = reg.tree_
    want = np.zeros(5)
    for i in np.flatnonzero(t.feature >= 0):
        ssb, ssw = t.split_stat("ss_between")[i], t.split_stat("ss_within")[i]
        df1, df2 = t.split_stat("df")[i], t.split_stat("df2")[i]
        want[t.feature[i]] += max(0.0, ssb - df1 * ssw / df2) / t.value[0, 2]
    np.testing.assert_allclose(reg.feature_importances_, want / want.sum())


def test_section_11_ranking():
    X, y, _ = section_11_data()
    clf = CHAIDClassifier().fit(X[:5000], y[:5000])
    csi = clf.feature_importances_
    assert csi[0] > 0.3 and csi[1] > 0.3
    assert csi[2] < 0.05 and csi[3] < 0.05 and csi[4] < 0.05
    pi = clf.predictor_importance
    assert pi.sum() == pytest.approx(1.0)
    assert pi[0] > 0.25 and pi[1] > 0.25 and max(pi[2:]) < 0.05


def brute_force(model, X, f=None, classifier=True):
    """Definition: predict every row with column j set to each value."""
    enc = model.encoder_
    codes = enc.transform(X)
    n = X.shape[0]
    fw = np.ones(n) if f is None else f
    N = fw.sum()

    def pred(cod):
        nodes = model._dispatch_apply(cod)
        return nodes

    S = np.zeros(X.shape[1])
    base = model._predict_codes(codes)
    F = base.reshape(n, -1)
    mean_f = fw @ F / N
    var_f = fw @ (F - mean_f) ** 2 / N
    for j in range(X.shape[1]):
        share = np.bincount(codes[j], weights=fw, minlength=enc.columns[j].n_codes) / N
        E = []
        for k in np.flatnonzero(share > 0):
            c = codes.copy()
            c[j] = k
            E.append(fw @ model._predict_codes(c).reshape(n, -1) / N)
        E = np.array(E)
        w = share[share > 0]
        Ebar = w @ E
        var_g = w @ (E - Ebar) ** 2
        keep = var_f > 1e-15
        S[j] = np.mean(var_g[keep] / var_f[keep])
    return S / S.sum() if S.sum() > 0 else S


def predict_codes_single(model):
    from fastchaid import _dispatch as D

    def run(codes):
        nodes = D.apply(model.tree_, codes, model.encoder_.arrays()[0], n_jobs=1)
        return model.tree_.mean[nodes] if model._target == "continuous" \
            else model.tree_.proba[nodes]
    return run


def predict_codes_ensemble(model):
    from fastchaid import _dispatch as D

    def run(codes):
        nodes = D.apply_trees(model.trees_, codes, model.encoder_.arrays()[0])
        return model._combined_from_nodes(nodes)
    return run


@pytest.mark.parametrize("make", [
    lambda: CHAIDClassifier(min_parent=40, min_child=20),
    lambda: CHAIDClassifier(target="ordinal", min_parent=40, min_child=20),
    lambda: CHAIDRegressor(min_parent=40, min_child=20),
])
def test_single_tree_matches_brute_force(make):
    X, y, z = section_11_data(1, n=3000)
    X[np.random.default_rng(0).random(len(y)) < 0.05, 1] = np.nan
    model = make()
    target = z if isinstance(model, CHAIDRegressor) else y
    w = np.random.default_rng(2).integers(1, 3, len(y)).astype(float)
    model.fit(X, target, sample_weight=w)
    model._predict_codes = predict_codes_single(model)
    np.testing.assert_allclose(model.predictor_importance, brute_force(model, X, w),
                               rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("kw", [
    dict(), dict(combining_rule="highest_mean_probability"),
    dict(combining_rule="highest_probability"), dict(ensemble="boosting"),
    dict(max_features=2, feature_scope="node"),
])
def test_ensemble_classifier_matches_brute_force(kw):
    X, y, _ = section_11_data(3, n=2000)
    model = fce.CHAIDClassifier(n_estimators=5, min_parent=40, min_child=20, **kw).fit(X, y)
    model._predict_codes = predict_codes_ensemble(model)
    np.testing.assert_allclose(model.predictor_importance, brute_force(model, X),
                               rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("kw", [dict(), dict(combining_rule="median"),
                                dict(ensemble="boosting")])
def test_ensemble_regressor_matches_brute_force(kw):
    X, _, z = section_11_data(4, n=2000)
    model = fce.CHAIDRegressor(n_estimators=4, min_parent=40, min_child=20, **kw).fit(X, z)
    model._predict_codes = predict_codes_ensemble(model)
    np.testing.assert_allclose(model.predictor_importance, brute_force(model, X, None, False),
                               rtol=1e-9, atol=1e-12)


def test_ensemble_csi_is_the_average_of_the_trees():
    X, y, _ = section_11_data(5, n=3000)
    m = fce.CHAIDClassifier(n_estimators=6, max_features=2).fit(X, y)
    per_tree = [I.tree_csi(t, 5) for t in m.trees_]
    with_split = [v for v, has in per_tree if has]
    want = np.mean(with_split, axis=0)
    np.testing.assert_allclose(m.feature_importances_, want / want.sum())
    b = fce.CHAIDClassifier(ensemble="boosting", n_estimators=4).fit(X, y)
    per = [I.tree_csi(t, 5) for t in b.trees_]
    want = sum(w * v for (v, has), w in zip(per, b.estimator_weights_) if has)
    np.testing.assert_allclose(b.feature_importances_, want / want.sum())


def test_no_split_gives_zeros_and_not_fitted_errors():
    X, y, _ = section_11_data(6, n=500)
    clf = CHAIDClassifier(max_depth=0).fit(X, y)
    assert (clf.feature_importances_ == 0).all() and (clf.predictor_importance == 0).all()
    fresh = CHAIDClassifier()
    for name in ("feature_importance", "predictor_importance"):
        with pytest.raises(NotFittedError):
            getattr(fresh, name)
        assert not hasattr(fresh, name)


def test_importance_does_not_depend_on_n_jobs_or_row_order():
    X, y, _ = section_11_data(7, n=6000)
    a = CHAIDClassifier(n_jobs=1).fit(X, y)
    b = CHAIDClassifier(n_jobs=4).fit(X, y)
    np.testing.assert_array_equal(a.predictor_importance, b.predictor_importance)
    perm = np.random.default_rng(0).permutation(len(y))
    c = CHAIDClassifier().fit(X[perm], y[perm])
    np.testing.assert_allclose(c.predictor_importance, a.predictor_importance, rtol=1e-9)
