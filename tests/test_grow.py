"""Whole trees (build step 6): the compiled grower against the pure-Python
reference (tests/reference.py), the stopping rules, and routing of rows."""

import math

import numpy as np
import pytest

import reference as R
from fastchaid._native import _entry as E


def make_data(seed, n=600, target="nominal", J=3, missing=True, weights=False):
    rng = np.random.default_rng(seed)
    cats = [4, 6, 3, 8, 5]
    kinds = [0, 1, 0, 1, 1]
    P = len(cats)
    X = np.empty((P, n), dtype=np.uint16)
    for p, c in enumerate(cats):
        X[p] = rng.integers(0, c, n)
        if missing and p in (1, 3):
            X[p][rng.random(n) < 0.08] = c          # the missing code
    n_codes = np.array([c + 2 for c in cats], dtype=np.int32)
    kind = np.array(kinds, dtype=np.int32)
    miss = np.array(cats, dtype=np.int32)
    signal = (X[0] == 1) * 1.2 + (X[1].astype(float) / 6) * 1.5 + (X[3] > 5) * 0.8
    noise = rng.normal(0, 1, n)
    if target == "continuous":
        y = signal + noise
    else:
        z = signal + noise
        y = np.digitize(z, np.quantile(z, np.linspace(0, 1, J + 1)[1:-1])).astype(np.int32)
    f = cw = None
    if weights:
        f = rng.integers(1, 4, n).astype(float)
        cw = rng.uniform(0.5, 2.0, n)
    return X, n_codes, kind, miss, y, f, cw


def compare(tree, ref, J, cont=False):
    m = len(ref)
    assert len(tree["feature"]) == m
    for i, node in enumerate(ref):
        assert tree["parent"][i] == node["parent"]
        assert tree["depth"][i] == node["depth"]
        assert tree["feature"][i] == node["feature"], i
        assert E.LEAF_REASONS[tree["reason"][i]] == node["reason"], i
        if cont:
            np.testing.assert_allclose(tree["value"][i], node["value"], rtol=1e-9, atol=1e-9)
        else:
            np.testing.assert_allclose(tree["value"][i][:J], node["value"], rtol=0, atol=1e-9)
        if node["feature"] < 0:
            assert tree["n_children"][i] == 0
            assert np.isnan(tree["split"][i]).all()
            continue
        children = node["children"]
        assert tree["n_children"][i] == len(children)
        assert tree["first_child"][i] == children[0]
        K = len(node["map"])
        off = tree["map_offset"][i]
        assert list(tree["map"][off:off + K]) == node["map"]
        sp = dict(zip(E.SPLIT_FIELDS, tree["split"][i]))
        assert sp["adj_logp"] == pytest.approx(node["split"]["adj_logp"], rel=1e-8, abs=1e-10)
        assert sp["logp"] == pytest.approx(node["split"]["logp"], rel=1e-8, abs=1e-10)
        assert sp["n_categories"] == node["split"]["n_categories"]
        # the regrouped rows of each child are the reference's rows (as sets)
        for c in children:
            seg = tree["rows"][tree["row_start"][c]:tree["row_end"][c]]
            assert sorted(seg) == sorted(ref[c]["rows"])


SETTINGS = [
    dict(),
    dict(compat="spss"),
    dict(method="exhaustive"),
    dict(resplit=True, alpha_merge=0.2, alpha_split_merge=0.1),
    dict(chi2="likelihood", min_parent=50, min_child=20, max_depth=None),
    dict(max_nodes=6, min_parent=30, min_child=10),
    dict(alpha_split=1e-6),
]


def grow_both(X, n_codes, kind, miss, y, f, cw, **kw):
    gs = E.GrowSettings(**kw)
    tree = E.grow_tree(X, n_codes, kind, miss, y, f, cw, np.arange(X.shape[1]), gs)
    ref = R.grow_tree(X, n_codes, kind, miss, y, f, cw, **kw)
    return tree, ref


@pytest.mark.parametrize("settings", SETTINGS)
@pytest.mark.parametrize("seed", range(3))
def test_nominal_target_matches_reference(seed, settings):
    X, n_codes, kind, miss, y, f, cw = make_data(seed)
    kw = dict(target="nominal", n_classes=3, **settings)
    tree, ref = grow_both(X, n_codes, kind, miss, y, f, cw, **kw)
    compare(tree, ref, 3)


@pytest.mark.parametrize("settings", SETTINGS[:4])
@pytest.mark.parametrize("seed", range(2))
def test_weighted_nominal_target_matches_reference(seed, settings):
    X, n_codes, kind, miss, y, f, cw = make_data(seed + 10, n=400, weights=True)
    kw = dict(target="nominal", n_classes=3, eps=1e-10, max_iter=1000, **settings)
    tree, ref = grow_both(X, n_codes, kind, miss, y, f, cw, **kw)
    compare(tree, ref, 3)


@pytest.mark.parametrize("settings", SETTINGS[:5])
@pytest.mark.parametrize("seed", range(2))
def test_ordinal_target_matches_reference(seed, settings):
    X, n_codes, kind, miss, y, f, cw = make_data(seed + 20, n=500, J=4)
    kw = dict(target="ordinal", n_classes=4, eps=1e-10, max_iter=1000, **settings)
    tree, ref = grow_both(X, n_codes, kind, miss, y, f, cw, **kw)
    compare(tree, ref, 4)


@pytest.mark.parametrize("settings", SETTINGS)
@pytest.mark.parametrize("seed", range(3))
def test_continuous_target_matches_reference(seed, settings, ):
    X, n_codes, kind, miss, y, f, cw = make_data(seed + 30, target="continuous",
                                                 weights=seed == 2)
    kw = dict(target="continuous", **settings)
    tree, ref = grow_both(X, n_codes, kind, miss, y, f, cw, **kw)
    compare(tree, ref, 1, cont=True)


def test_trees_are_not_trivial():
    X, n_codes, kind, miss, y, f, cw = make_data(0)
    tree = E.grow_tree(X, n_codes, kind, miss, y, f, cw, np.arange(X.shape[1]),
                       E.GrowSettings(n_classes=3))
    assert (tree["feature"] >= 0).sum() >= 3
    assert tree["depth"].max() >= 2


# ---------------------------------------------------------------------------
# Stopping rules


def test_stopping_rules():
    X, n_codes, kind, miss, y, f, cw = make_data(1)
    rows = np.arange(X.shape[1])
    t = E.grow_tree(X, n_codes, kind, miss, y, f, cw, rows,
                    E.GrowSettings(n_classes=3, max_depth=0))
    assert len(t["feature"]) == 1 and E.LEAF_REASONS[t["reason"][0]] == "max_depth"
    t = E.grow_tree(X, n_codes, kind, miss, y, f, cw, rows,
                    E.GrowSettings(n_classes=3, min_parent=10**6))
    assert E.LEAF_REASONS[t["reason"][0]] == "min_parent"
    t = E.grow_tree(X, n_codes, kind, miss, np.zeros_like(y), f, cw, rows,
                    E.GrowSettings(n_classes=3))
    assert E.LEAF_REASONS[t["reason"][0]] == "pure"
    t = E.grow_tree(X, n_codes, kind, miss, y, f, cw, rows,
                    E.GrowSettings(n_classes=3, alpha_split=1e-300))
    assert E.LEAF_REASONS[t["reason"][0]] == "not_significant"
    t = E.grow_tree(X, n_codes, kind, miss, y, f, cw, rows,
                    E.GrowSettings(n_classes=3, min_child=400))
    assert E.LEAF_REASONS[t["reason"][0]] == "no_predictor"
    for limit in (1, 2, 3, 5, 9):
        t = E.grow_tree(X, n_codes, kind, miss, y, f, cw, rows,
                        E.GrowSettings(n_classes=3, max_nodes=limit, min_parent=2,
                                       min_child=1, max_depth=None))
        assert len(t["feature"]) <= max(limit, 1)


def test_min_child_and_depth_hold():
    X, n_codes, kind, miss, y, f, cw = make_data(2, n=2000)
    t = E.grow_tree(X, n_codes, kind, miss, y, f, cw, np.arange(2000),
                    E.GrowSettings(n_classes=3, min_parent=100, min_child=50, max_depth=3))
    sizes = t["value"][:, :3].sum(axis=1)
    assert (sizes[1:] >= 50).all()
    assert t["depth"].max() <= 3
    split = t["feature"] >= 0
    assert (sizes[split] >= 100).all()
    assert (t["split"][split, 4] <= math.log(0.05)).all()


def test_use_predictor_and_rows_subset():
    X, n_codes, kind, miss, y, f, cw = make_data(3)
    use = np.array([0, 1, 0, 1, 1], dtype=np.uint8)
    rows = np.arange(0, X.shape[1], 2)
    kw = dict(n_classes=3, min_parent=40, min_child=20)
    t = E.grow_tree(X, n_codes, kind, miss, y, f, cw, rows, E.GrowSettings(**kw),
                    use_predictor=use)
    assert set(t["feature"][t["feature"] >= 0]) <= {1, 3, 4}
    assert sorted(t["rows"]) == list(rows)
    ref = R.grow_tree(X, n_codes, kind, miss, y, None, None, rows, use_predictor=use, **kw)
    compare(t, ref, 3)


def test_chunk_size_does_not_change_the_tree():
    X, n_codes, kind, miss, y, f, cw = make_data(4, weights=True)
    rows = np.arange(X.shape[1])
    base = E.grow_tree(X, n_codes, kind, miss, y, f, cw, rows, E.GrowSettings(n_classes=3))
    for chunk in (1, 7, 64):
        t = E.grow_tree(X, n_codes, kind, miss, y, f, cw, rows,
                        E.GrowSettings(n_classes=3, chunk_size=chunk))
        for key in ("feature", "n_children", "map", "parent"):
            np.testing.assert_array_equal(t[key], base[key])


def test_cancel():
    X, n_codes, kind, miss, y, f, cw = make_data(0)
    with pytest.raises(KeyboardInterrupt):
        E.grow_tree(X, n_codes, kind, miss, y, f, cw, np.arange(X.shape[1]),
                    E.GrowSettings(n_classes=3), cancel=np.ones(1, dtype=np.int32))


def test_input_checks():
    X, n_codes, kind, miss, y, f, cw = make_data(0)
    rows = np.arange(X.shape[1])
    gs = E.GrowSettings(n_classes=3)
    bad = X.copy()
    bad[2, 5] = n_codes[2]
    with pytest.raises(ValueError, match="predictor 2"):
        E.grow_tree(bad, n_codes, kind, miss, y, f, cw, rows, gs)
    with pytest.raises(ValueError, match="row numbers"):
        E.grow_tree(X, n_codes, kind, miss, y, f, cw, rows + 1, gs)
    yb = y.copy()
    yb[0] = 3
    with pytest.raises(ValueError, match="class codes"):
        E.grow_tree(X, n_codes, kind, miss, yb, f, cw, rows, gs)
    with pytest.raises(ValueError):
        E.GrowSettings(method="kass")


# ---------------------------------------------------------------------------
# Routing rows


def test_apply_matches_training_segments():
    X, n_codes, kind, miss, y, f, cw = make_data(5, n=1500)
    t = E.grow_tree(X, n_codes, kind, miss, y, f, cw, np.arange(1500),
                    E.GrowSettings(n_classes=3))
    leaf = E.apply(t["feature"], t["first_child"], t["map_offset"], t["map"], X, n_codes)
    for i in np.flatnonzero(t["feature"] < 0):
        seg = t["rows"][t["row_start"][i]:t["row_end"][i]]
        assert (leaf[seg] == i).all()
    assert (t["feature"][leaf] < 0).all()


def test_apply_unseen_and_gaps():
    # one ordinal predictor 0..5 (+ missing 6, unseen 7); category 2 never
    # occurs, so it follows its lower neighbour 1; unseen stops at the root
    rng = np.random.default_rng(0)
    n = 3000
    x = rng.choice([0, 1, 3, 4, 5], n).astype(np.uint16)
    y = (x >= 3).astype(np.int32)
    flip = rng.random(n) < 0.1
    y[flip] = 1 - y[flip]
    X = x[None, :].copy()
    n_codes = np.array([8], dtype=np.int32)
    t = E.grow_tree(X, n_codes, np.array([1], np.int32), np.array([6], np.int32), y, None,
                    None, np.arange(n), E.GrowSettings(n_classes=2, max_depth=1))
    assert t["feature"][0] == 0
    m = t["map"][:8]
    assert m[2] == m[1] and m[3] != m[1]
    assert m[6] == -1 and m[7] == -1
    probe = np.array([[2, 7, 6]], dtype=np.uint16)
    leaf = E.apply(t["feature"], t["first_child"], t["map_offset"], t["map"], probe, n_codes)
    assert leaf[0] == t["first_child"][0] + m[1]
    assert leaf[1] == 0 and leaf[2] == 0


def test_apply_rejects_inconsistent_trees():
    X, n_codes, kind, miss, y, f, cw = make_data(0)
    t = E.grow_tree(X, n_codes, kind, miss, y, f, cw, np.arange(X.shape[1]),
                    E.GrowSettings(n_classes=3))
    bad = t["map"].copy()
    bad[:] = 99
    with pytest.raises(ValueError):
        E.apply(t["feature"], t["first_child"], t["map_offset"], bad, X, n_codes)
