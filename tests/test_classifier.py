"""The public classifier: fit / predict / predict_proba / apply / exports,
weights, ordinal targets, parameter checks, persistence."""

import pickle

import numpy as np
import pytest

from fastchaid import CHAIDClassifier
from fastchaid._compat import NotFittedError
from fastchaid._native import _entry as E


def data(seed=0, n=3000):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.integers(0, 5, n), rng.normal(size=n),
                         rng.integers(0, 3, n)]).astype(float)
    X[rng.random(n) < 0.05, 1] = np.nan
    z = (X[:, 0] >= 3) * 1.0 + np.nan_to_num(X[:, 1]) * 0.8 + rng.normal(0, 0.7, n)
    y = np.where(z > 1.2, "high", np.where(z > 0, "mid", "low"))
    return X, y


def test_fit_predict():
    X, y = data()
    clf = CHAIDClassifier().fit(X, y)
    assert list(clf.classes_) == ["high", "low", "mid"]
    assert clf.node_count > 3 and clf.n_leaves >= 2 and clf.get_depth() >= 1
    proba = clf.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    pred = clf.predict(X)
    np.testing.assert_array_equal(pred, clf.classes_[np.argmax(proba, axis=1)])
    assert clf.score(X, y) > 0.6
    leaves = clf.apply(X)
    assert (clf.tree_.feature[leaves] < 0).all()


def test_same_tree_as_the_compiled_grower():
    X, y = data(1)
    clf = CHAIDClassifier(n_jobs=1).fit(X, y)
    codes = clf.encoder_.transform(X)
    n_codes, kind, miss = clf.encoder_.arrays()
    yc = np.searchsorted(clf.classes_, y).astype(np.int32)
    arrays = E.grow_tree(codes, n_codes, kind, miss, yc, None, None, np.arange(len(y)),
                         E.GrowSettings(n_classes=3))
    np.testing.assert_array_equal(arrays["feature"], clf.tree_.feature)
    np.testing.assert_array_equal(arrays["map"], clf.tree_.map)


def test_n_jobs_does_not_change_the_tree():
    X, y = data(2, n=20000)
    a = CHAIDClassifier(n_jobs=1).fit(X, y)
    b = CHAIDClassifier(n_jobs=4).fit(X, y)
    np.testing.assert_array_equal(a.tree_.value, b.tree_.value)
    np.testing.assert_array_equal(a.tree_.map, b.tree_.map)


def test_frequency_weights_equal_repeated_rows():
    X, y = data(3, n=1500)
    w = np.random.default_rng(0).integers(0, 4, len(y))
    a = CHAIDClassifier().fit(X, y, sample_weight=w)
    b = CHAIDClassifier().fit(np.repeat(X, w, axis=0), np.repeat(y, w))
    np.testing.assert_array_equal(a.tree_.feature, b.tree_.feature)
    np.testing.assert_allclose(a.tree_.value, b.tree_.value)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))


def test_case_weights_change_the_tests_not_the_counts():
    X, y = data(4)
    cw = np.random.default_rng(1).uniform(0.5, 2.0, len(y))
    clf = CHAIDClassifier().fit(X, y, case_weight=cw)
    np.testing.assert_allclose(clf.tree_.class_counts[0].sum(), len(y))
    assert clf.tree_.value[0, 3:].sum() == pytest.approx(cw.sum())


def test_missing_target_rows_are_skipped():
    X, y = data(5)
    y = y.astype(object)
    y[:100] = None
    clf = CHAIDClassifier().fit(X, y)
    assert clf.tree_.n_node_samples[0] == len(y) - 100
    assert None not in list(clf.classes_)


def test_ordinal_target():
    X, y = data(6)
    order = {"low": 1, "mid": 2, "high": 3}
    yo = np.array([order[v] for v in y])
    clf = CHAIDClassifier(target="ordinal").fit(X, yo)
    assert list(clf.classes_) == [1, 2, 3]
    assert clf.score(X, yo) > 0.5
    with pytest.raises(ValueError, match="scores"):
        CHAIDClassifier(target="ordinal", scores=[1, 2]).fit(X, yo)
    clf2 = CHAIDClassifier(target="ordinal", scores=[0, 1, 5]).fit(X, yo)
    assert clf2.node_count > 1
    with pytest.raises(ValueError, match="ordinal"):
        CHAIDClassifier(scores=[1, 2, 3]).fit(X, yo)


@pytest.mark.parametrize("params,error", [
    (dict(method="kass"), ValueError), (dict(compat="sas"), ValueError),
    (dict(alpha_split=0), ValueError), (dict(alpha_merge=1.5), ValueError),
    (dict(resplit=True, alpha_split_merge=0.06), ValueError),
    (dict(resplit="yes"), TypeError), (dict(min_parent=-1), ValueError),
    (dict(max_depth=-1), ValueError), (dict(max_depth=2.5), TypeError),
    (dict(max_nodes=0), ValueError), (dict(max_bins=1), ValueError),
    (dict(n_jobs=0), ValueError), (dict(chi2="g2"), ValueError),
    (dict(target="continuous"), ValueError), (dict(epsilon=0), ValueError),
    (dict(max_iterations=0), ValueError),
])
def test_parameter_checks(params, error):
    X, y = data()
    with pytest.raises(error):
        CHAIDClassifier(**params).fit(X[:300], y[:300])


def test_not_fitted():
    clf = CHAIDClassifier()
    for call in (lambda: clf.predict([[1, 2, 3]]), lambda: clf.to_text(),
                 lambda: clf.node_count):
        with pytest.raises(NotFittedError):
            call()


def test_exports_and_pickle():
    X, y = data(7)
    clf = CHAIDClassifier().fit(X, y)
    assert clf.to_text().startswith("root: node 0")
    assert "x0" in clf.to_text()
    assert len(clf.to_rules()) == clf.n_leaves
    back = pickle.loads(pickle.dumps(clf))
    np.testing.assert_array_equal(back.predict(X), clf.predict(X))


def test_kass_settings_grow_bigger_trees():
    X, y = data(8)
    spss = CHAIDClassifier().fit(X, y)
    kass = CHAIDClassifier(resplit=True, min_parent=0, min_child=0, max_depth=None,
                           max_nodes=None).fit(X, y)
    assert kass.node_count >= spss.node_count


def test_unseen_category_stops_at_the_split():
    rng = np.random.default_rng(0)
    n = 2000
    color = rng.choice(np.array(["red", "green", "blue"], dtype=object), n)
    y = (color == "red").astype(int)
    flip = rng.random(n) < 0.1
    y[flip] = 1 - y[flip]
    X = color.reshape(-1, 1)
    clf = CHAIDClassifier(max_depth=1).fit(X, y)
    probe = np.array([["purple"], ["red"]], dtype=object)
    with pytest.warns(UserWarning, match="purple"):
        nodes = clf.apply(probe)
    clf.set_params(warn_unseen=False)
    assert nodes[0] == 0 and nodes[1] != 0
    np.testing.assert_allclose(clf.predict_proba(probe)[0], clf.tree_.proba[0])
