"""Ensembles (build step 9): bagging, random subsets, boosting, combining
rules, out-of-bag scoring, seeds and option checks."""

import math
import pickle

import numpy as np
import pytest

import fastchaid.ensemble as fce
from fastchaid import CHAIDClassifier, CHAIDRegressor
from fastchaid import _dispatch as D
from fastchaid.ensemble import _base, _combine


def data(seed=0, n=3000, P=6):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.integers(0, 5, n)] + [rng.normal(size=n) for _ in range(P - 2)]
                        + [rng.integers(0, 3, n)]).astype(float)
    z = (X[:, 0] >= 3) * 1.0 + X[:, 1] * 0.8 + X[:, 2] * 0.3 + rng.normal(0, 0.7, n)
    return X, np.where(z > 1.2, "a", np.where(z > 0, "b", "c")), z


def same_trees(a, b):
    assert len(a.trees_) == len(b.trees_)
    for s, t in zip(a.trees_, b.trees_):
        np.testing.assert_array_equal(s.feature, t.feature)
        np.testing.assert_array_equal(s.map, t.map)
        np.testing.assert_array_equal(s.value, t.value)


@pytest.mark.parametrize("kw", [dict(), dict(max_features=2), dict(max_features="sqrt",
                                                                   feature_scope="node"),
                                dict(ensemble="boosting", n_estimators=5)])
def test_same_seed_same_ensemble_for_any_n_jobs(kw):
    X, y, _ = data()
    a = fce.CHAIDClassifier(n_jobs=1, n_estimators=kw.pop("n_estimators", 12), **kw).fit(X, y)
    b = fce.CHAIDClassifier(n_jobs=4, n_estimators=a.n_estimators_, **kw).fit(X, y)
    same_trees(a, b)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))
    c = fce.CHAIDClassifier(n_jobs=1, n_estimators=a.n_estimators_, random_state=1,
                            **kw).fit(X, y)
    assert any(not np.array_equal(s.value, t.value) for s, t in zip(a.trees_, c.trees_)) \
        or kw.get("ensemble") == "boosting"


def test_regressor_same_seed_same_ensemble():
    X, _, z = data(1)
    for kw in (dict(), dict(ensemble="boosting")):
        a = fce.CHAIDRegressor(n_jobs=1, **kw).fit(X, z)
        b = fce.CHAIDRegressor(n_jobs=3, **kw).fit(X, z)
        same_trees(a, b)
        np.testing.assert_array_equal(a.predict(X), b.predict(X))


def test_defaults_and_resolution():
    X, y, _ = data()
    m = fce.CHAIDClassifier().fit(X, y)
    assert (m.ensemble_, m.n_estimators_, m.combining_rule_) == ("bagging", 10, "voting")
    assert m.max_features_ == X.shape[1] and m.random_state_ == 666
    assert repr(m) == "ensemble.CHAIDClassifier()"
    m = fce.CHAIDClassifier(max_features=0.5).fit(X, y)
    assert m.n_estimators_ == 100 and m.max_features_ == 3
    m = fce.CHAIDClassifier(goal="accuracy", n_estimators=4).fit(X, y)
    b = fce.CHAIDClassifier(ensemble_method="boosting", n_estimators=4).fit(X, y)
    assert m.ensemble_ == b.ensemble_ == "boosting" and m.combining_rule_ == "samme"
    same_trees(m, b)
    r = fce.CHAIDRegressor(ensemble="boosting", n_estimators=3).fit(X, X[:, 1])
    assert r.combining_rule_ == "weighted_median"
    assert not isinstance(m, CHAIDClassifier)


@pytest.mark.parametrize("kw,error", [
    (dict(ensemble="bagging", goal="accuracy"), ValueError),
    (dict(ensemble="bag"), ValueError), (dict(goal="speed"), ValueError),
    (dict(ensemble="boosting", max_features=2), ValueError),
    (dict(ensemble="boosting", combining_rule="voting"), ValueError),
    (dict(ensemble="boosting", out_of_bag=True), ValueError),
    (dict(ensemble="boosting", feature_scope="node"), ValueError),
    (dict(feature_scope="node"), ValueError), (dict(feature_scope="leaf"), ValueError),
    (dict(max_features=0), ValueError), (dict(max_features=99), ValueError),
    (dict(max_features=1.5), ValueError), (dict(max_features="half"), ValueError),
    (dict(combining_rule="mean"), ValueError), (dict(n_estimators=0), ValueError),
    (dict(random_state=1, seed=2), ValueError), (dict(random_state="x"), TypeError),
    (dict(out_of_bag="yes"), ValueError),
])
def test_option_checks(kw, error):
    X, y, _ = data(n=400)
    with pytest.raises(error):
        fce.CHAIDClassifier(n_estimators=kw.pop("n_estimators", 2), **kw).fit(X, y)


def test_seed_alias_and_random_seeds():
    X, y, _ = data(n=800)
    a = fce.CHAIDClassifier(seed=5, n_estimators=3).fit(X, y)
    b = fce.CHAIDClassifier(random_state=5, n_estimators=3).fit(X, y)
    assert a.random_state_ == b.random_state_ == 5
    same_trees(a, b)
    c = fce.CHAIDClassifier(random_state=None, n_estimators=2).fit(X, y)
    d = fce.CHAIDClassifier(random_state=None, n_estimators=2).fit(X, y)
    assert c.random_state_ != d.random_state_
    g = fce.CHAIDClassifier(random_state=np.random.default_rng(3), n_estimators=2).fit(X, y)
    assert isinstance(g.random_state_, int)


def test_bagging_trees_see_bootstrap_samples():
    X, y, _ = data(2, n=1000)
    m = fce.CHAIDClassifier(n_estimators=5).fit(X, y)
    for i, t in enumerate(m.trees_):
        fm = D.bootstrap(666, _base.stream(_base.TAG_BOOTSTRAP, i), np.ones(1000), 1000)
        assert t.n_node_samples[0] == 1000
        y_codes = np.searchsorted(m.classes_, y)
        np.testing.assert_allclose(t.class_counts[0], np.bincount(y_codes, weights=fm,
                                                                  minlength=3))


def test_random_subspace_trees_use_their_subset():
    X, y, _ = data(3)
    m = fce.CHAIDClassifier(max_features=2, n_estimators=8).fit(X, y)
    for i, t in enumerate(m.trees_):
        allowed = set(D.choose_subset(666, _base.stream(_base.TAG_TREE_SUBSET, i), 6, 2))
        assert set(t.feature[t.feature >= 0]) <= allowed


def test_out_of_bag_rows_are_the_zero_weight_rows():
    X, y, _ = data(4, n=600)
    m = fce.CHAIDClassifier(n_estimators=4, out_of_bag=True,
                            combining_rule="highest_mean_probability").fit(X, y)
    inbag = np.array([D.bootstrap(666, _base.stream(_base.TAG_BOOTSTRAP, i), np.ones(600), 600)
                      > 0 for i in range(4)])
    never_out = inbag.all(axis=0)
    assert np.isnan(m.oob_decision_function_[never_out]).all()
    assert not np.isnan(m.oob_decision_function_[~never_out]).any()
    # by hand: mean probability of the trees that left the row out
    nodes = m.apply(X)
    r = np.flatnonzero(~never_out)[0]
    probs = [m.trees_[t].proba[nodes[r, t]] for t in range(4) if not inbag[t, r]]
    np.testing.assert_allclose(m.oob_decision_function_[r], np.mean(probs, axis=0))
    assert 0.4 < m.oob_score_ <= 1
    score = fce.CHAIDClassifier(n_estimators=4, out_of_bag=lambda a, b: 0.123).fit(X, y)
    assert score.oob_score_ == 0.123
    reg = fce.CHAIDRegressor(n_estimators=4, out_of_bag=True).fit(X, X[:, 1])
    assert np.isnan(reg.oob_prediction_[never_out]).all() and reg.oob_score_ > 0.5


def test_combine_classes_rules():
    P = np.array([[[0.6, 0.4, 0.0]], [[0.1, 0.5, 0.4]], [[0.45, 0.3, 0.25]],
                  [[0.2, 0.7, 0.1]]])          # 4 trees, 1 row: votes 0, 1, 0, 1
    pred, proba, conf = _combine.classes(P, "voting")
    # tie 2:2; mean probability among voters: class 0 0.525, class 1 0.6 -> class 1
    assert pred[0] == 1 and conf[0] == pytest.approx(0.6)
    np.testing.assert_allclose(proba[0], [0.5, 0.5, 0.0])
    pred, proba, conf = _combine.classes(P, "highest_probability")
    assert pred[0] == 1 and conf[0] == pytest.approx(0.7)
    np.testing.assert_allclose(proba[0], P[3, 0])
    pred, proba, conf = _combine.classes(P, "highest_mean_probability")
    np.testing.assert_allclose(proba[0], P[:, 0].mean(axis=0))
    w = np.array([1.0, 0.2, 1.0, 0.2])
    pred, proba, conf = _combine.classes(P, "samme", w, np.random.default_rng(0))
    assert pred[0] == 0
    np.testing.assert_allclose(proba[0], [2 / 2.4, 0.4 / 2.4, 0])
    assert conf[0] == pytest.approx((0.6 + 0.45) / 2)
    Pn = P.copy()
    Pn[:, 0] = np.nan
    assert _combine.classes(Pn, "voting")[0][0] == -1


def test_samme_ties_are_random_but_reproducible():
    P = np.tile(np.array([[[1.0, 0.0]], [[0.0, 1.0]]]), (1, 2000, 1))
    a = _combine.classes(P, "samme", [1.0, 1.0], np.random.default_rng(1))[0]
    b = _combine.classes(P, "samme", [1.0, 1.0], np.random.default_rng(1))[0]
    np.testing.assert_array_equal(a, b)
    assert 0.4 < a.mean() < 0.6


def test_combine_values():
    V = np.array([[1.0, 5.0], [3.0, np.nan], [2.0, 7.0]])
    np.testing.assert_allclose(_combine.values(V, "mean"), [2.0, 6.0])
    np.testing.assert_allclose(_combine.values(V, "median"), [2.0, 6.0])
    # SPSS weighted median: smallest value whose cumulative weight >= half
    v = _combine.values(np.array([[1.0], [2.0], [3.0], [4.0]]), "weighted_median",
                        [0.1, 0.2, 0.3, 0.4])
    assert v[0] == 3.0
    v = _combine.values(np.array([[4.0], [1.0], [3.0]]), "weighted_median", [0.6, 0.2, 0.2])
    assert v[0] == 4.0


def samme_by_hand(X, y, M):
    """SAMME as printed in the SPSS guide, with single trees and case weights."""
    classes = np.unique(y)
    C = len(classes)
    N = len(y)
    w = np.full(N, 1.0 / N)
    trees, omegas, errors = [], [], []
    for _ in range(M):
        t = CHAIDClassifier(n_jobs=1).fit(X, y, case_weight=w * N)
        miss = t.predict(X) != y
        err = float(np.sum(w * miss))
        errors.append(err)
        if err == 0:
            break
        omega = math.log((1 - err) / err) + math.log(C - 1)
        if omega > 0:
            trees.append(t)
            omegas.append(omega)
        a = w * np.exp(omega * miss)
        w = a / a.sum()
    return trees, omegas, errors


def test_samme_matches_the_guide():
    X, y, _ = data(5, n=1500)
    m = fce.CHAIDClassifier(ensemble="boosting", n_estimators=6).fit(X, y)
    trees, omegas, errors = samme_by_hand(X, y, 6)
    np.testing.assert_allclose(m.estimator_errors_, errors, rtol=1e-9)
    np.testing.assert_allclose(m.estimator_weights_, omegas, rtol=1e-9)
    for s, t in zip(m.trees_, trees):
        np.testing.assert_array_equal(s.feature, t.tree_.feature)


def test_adaboost_matches_the_guide():
    X, _, z = data(6, n=1500)
    N = len(z)
    w = np.full(N, 1.0 / N)
    omegas, errors = [], []
    for _ in range(4):
        t = CHAIDRegressor(n_jobs=1).fit(X, z, case_weight=w * N)
        e = np.abs(t.predict(X) - z)
        L = e / e.max()
        eps = float(np.sum(L * w))
        errors.append(eps)
        if eps < 0.5:
            omegas.append(math.log((1 - eps) / eps))
        a = w * (eps / (1 - eps)) ** (1 - L)
        w = a / a.sum()
    m = fce.CHAIDRegressor(ensemble="boosting", n_estimators=4).fit(X, z)
    np.testing.assert_allclose(m.estimator_errors_, errors, rtol=1e-9)
    np.testing.assert_allclose(m.estimator_weights_, omegas, rtol=1e-9)


def test_measures():
    X, y, z = data(7)
    m = fce.CHAIDClassifier(n_estimators=5).fit(X, y)
    meas = m.measures_
    counts = np.unique(y, return_counts=True)[1]
    assert meas["naive"] == pytest.approx(counts.max() / len(y))
    assert meas["reference"] == pytest.approx(CHAIDClassifier().fit(X, y).score(X, y))
    assert meas["ensemble"] == pytest.approx(m.score(X, y))
    for i, t in enumerate(m.trees_):
        pred = m.classes_[t.node_prediction()[m.apply(X)[:, i]]]
        assert meas["base"][i] == pytest.approx(np.mean(pred == y))
    votes = np.stack([m.classes_[t.node_prediction()[m.apply(X)[:, i]]]
                      for i, t in enumerate(m.trees_)])
    L = (votes == y).sum(axis=0)
    assert meas["diversity"] == pytest.approx(np.sum(L * (5 - L)) / (len(y) * 25))
    r = fce.CHAIDRegressor(n_estimators=3).fit(X, z)
    assert r.measures_["ensemble"] == pytest.approx(r.score(X, z))
    assert "diversity" not in fce.CHAIDRegressor(ensemble="boosting",
                                                 n_estimators=2).fit(X, z).measures_


def test_predict_apply_exports_pickle():
    X, y, _ = data(8)
    m = fce.CHAIDClassifier(n_estimators=3).fit(X, y)
    assert m.apply(X).shape == (len(y), 3)
    p = m.predict_proba(X)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    conf = m.predict_confidence(X)
    assert ((conf > 0) & (conf <= 1)).all()
    assert m.to_text(tree=2).startswith("root")
    with pytest.raises(IndexError):
        m.to_text(tree=3)
    back = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(back.predict(X), m.predict(X))
    assert m.score(X, y) > 0.6


def test_many_rows_in_blocks():
    X, y, _ = data(9, n=70000)
    m = fce.CHAIDClassifier(n_estimators=30, max_features=3, n_jobs=2).fit(X, y)
    assert m._block_size() < 70000
    single = fce.CHAIDClassifier(n_estimators=30, max_features=3, n_jobs=1).fit(X, y)
    np.testing.assert_array_equal(m.predict(X), single.predict(X))
