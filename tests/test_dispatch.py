"""Parallel paths (build step 7): every path and every n_jobs gives the same
tree, bit for bit; Ctrl+C stops a long fit."""

import _thread
import threading
import time

import numpy as np
import pytest

from fastchaid import _dispatch as D
from fastchaid import _tree as T
from fastchaid._native import _entry as E

KEYS = ("parent", "depth", "feature", "n_children", "reason", "first_child", "map_offset",
        "row_start", "row_end", "value", "split", "map", "rows")


def make_data(seed, n=20000, P=6, target="nominal", weights=False, K=8):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, K, (P, n)).astype(np.uint16)
    X[1][rng.random(n) < 0.05] = K                 # missing code
    n_codes = np.full(P, K + 2, dtype=np.int32)
    kind = np.array([p % 2 for p in range(P)], dtype=np.int32)
    miss = np.full(P, K, dtype=np.int32)
    z = (X[0] > 3) * 1.0 + (X[1] % 3 == 0) * 0.7 + X[2] / K + rng.normal(0, 1, n)
    f = cw = None
    if weights:
        f = rng.uniform(0.5, 3.0, n)
        cw = rng.uniform(0.5, 2.0, n)
    if target == "continuous":
        return X, n_codes, kind, miss, z, f, cw, E.GrowSettings(target="continuous",
                                                                min_parent=60, min_child=30)
    y = np.digitize(z, [0.5, 1.5]).astype(np.int32)
    return X, n_codes, kind, miss, y, f, cw, E.GrowSettings(n_classes=3, min_parent=60,
                                                           min_child=30, chunk_size=1024)


# thresholds small enough to force every path on small data
TINY = D.Thresholds(fit=10_000, big_node=20_000, batch=5_000, predict_rows=1_000)
CHUNKY = D.Thresholds(fit=10_000, big_node=1_000, batch=5_000, predict_rows=1_000)


def same(a, b):
    for k in KEYS:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


@pytest.mark.parametrize("target,weights", [("nominal", False), ("nominal", True),
                                            ("continuous", False), ("continuous", True)])
def test_every_path_gives_the_same_tree(target, weights):
    X, n_codes, kind, miss, y, f, cw, gs = make_data(1, target=target, weights=weights)
    rows = np.arange(X.shape[1])
    base = E.grow_tree(X, n_codes, kind, miss, y, f, cw, rows, gs)
    assert (base["feature"] >= 0).sum() > 5
    for th in (TINY, CHUNKY):
        for n_jobs in (1, 2, 3, 8):
            t = D.grow_tree(X, n_codes, kind, miss, y, f, cw, rows, gs, n_jobs=n_jobs,
                            thresholds=th)
            same(t, base)


@pytest.mark.parametrize("max_nodes", [3, 7, 20, 60])
def test_max_nodes_on_the_parallel_path(max_nodes):
    X, n_codes, kind, miss, y, f, cw, _ = make_data(2)
    gs = E.GrowSettings(n_classes=3, min_parent=20, min_child=10, max_depth=None,
                        max_nodes=max_nodes, alpha_split=0.5, alpha_merge=0.5)
    rows = np.arange(X.shape[1])
    base = E.grow_tree(X, n_codes, kind, miss, y, f, cw, rows, gs)
    t = D.grow_tree(X, n_codes, kind, miss, y, f, cw, rows, gs, n_jobs=4, thresholds=TINY)
    same(t, base)
    assert len(t["feature"]) <= max_nodes


def test_subsets_and_exhaustive():
    X, n_codes, kind, miss, y, f, cw, _ = make_data(3)
    gs = E.GrowSettings(n_classes=3, method="exhaustive", compat="spss", min_parent=60,
                        min_child=30)
    use = np.array([1, 0, 1, 1, 0, 1], dtype=np.uint8)
    rows = np.arange(0, X.shape[1], 3)
    base = E.grow_tree(X, n_codes, kind, miss, y, f, cw, rows, gs, use_predictor=use)
    for th in (TINY, CHUNKY):
        t = D.grow_tree(X, n_codes, kind, miss, y, f, cw, rows, gs, use_predictor=use,
                        n_jobs=4, thresholds=th)
        same(t, base)


def test_n_workers():
    assert D.n_workers(None) == 1
    assert D.n_workers(1) == 1
    assert D.n_workers(5) == 5
    assert D.n_workers(-1) == D.cpu_count()
    assert D.n_workers(-2) == max(1, D.cpu_count() - 1)
    assert D.n_workers(-1000) == 1
    with pytest.raises(ValueError):
        D.n_workers(0)
    with pytest.raises(TypeError):
        D.n_workers(1.5)


def test_parallel_apply():
    X, n_codes, kind, miss, y, f, cw, gs = make_data(4)
    arrays = E.grow_tree(X, n_codes, kind, miss, y, f, cw, np.arange(X.shape[1]), gs)
    tree = T.Tree(arrays, "nominal", 3)
    one = D.apply(tree, X, n_codes, n_jobs=1)
    many = D.apply(tree, X, n_codes, n_jobs=4, thresholds=TINY)
    np.testing.assert_array_equal(one, many)


def test_errors_in_tasks_propagate():
    X, n_codes, kind, miss, y, f, cw, gs = make_data(5)
    with pytest.raises(ValueError):
        D.grow_tree(X, n_codes, kind, miss, y, f, cw, np.arange(X.shape[1]) + 1, gs,
                    n_jobs=2, thresholds=TINY)


def long_fit_args(target="nominal"):
    rng = np.random.default_rng(0)
    n, P, K = 400_000, 40, 60
    X = rng.integers(0, K, (P, n)).astype(np.uint16)
    n_codes = np.full(P, K + 2, dtype=np.int32)
    kind = np.zeros(P, dtype=np.int32)
    miss = np.full(P, K, dtype=np.int32)
    y = rng.integers(0, 4, n).astype(np.int32)
    gs = E.GrowSettings(n_classes=4, method="exhaustive", alpha_split=1.0, alpha_merge=0.9,
                        min_parent=10, min_child=5, max_depth=None, max_nodes=None)
    return X, n_codes, kind, miss, y, None, None, np.arange(n), gs


@pytest.mark.parametrize("n_jobs", [1, 4])
@pytest.mark.parametrize("fit_threshold", [None, 10**12])
def test_ctrl_c_stops_a_long_fit(n_jobs, fit_threshold, monkeypatch):
    # fit_threshold=10**12: the long fit counts as "small" for the dispatch
    # (as with Windows' higher threshold) and must still stop on Ctrl+C
    if fit_threshold is not None:
        monkeypatch.setattr(D, "DEFAULT_THRESHOLDS", D.Thresholds(fit=fit_threshold))
    args = long_fit_args()
    timer = threading.Timer(0.5, _thread.interrupt_main)
    t0 = time.perf_counter()
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            D.grow_tree(*args, n_jobs=n_jobs)
    finally:
        timer.cancel()
    assert time.perf_counter() - t0 < 10


def test_cancel_flag_from_another_thread():
    args = long_fit_args()
    flag = np.zeros(1, dtype=np.int32)
    g = E.Grower(*args, cancel=flag)
    threading.Timer(0.3, lambda: flag.__setitem__(0, 1)).start()
    with pytest.raises(KeyboardInterrupt):
        g.grow_rest()


def test_node_subsets_on_every_path():
    X, n_codes, kind, miss, y, f, cw, _ = make_data(6)
    rows = np.arange(X.shape[1])
    gs = E.GrowSettings(n_classes=3, min_parent=60, min_child=30, chunk_size=1024,
                        node_k=2, seed=12345, stream=7 << 32)
    base = E.grow_tree(X, n_codes, kind, miss, y, f, cw, rows, gs)
    used = set(base["feature"][base["feature"] >= 0])
    assert len(used) >= 3          # different nodes see different subsets
    for th in (TINY, CHUNKY):
        same(D.grow_tree(X, n_codes, kind, miss, y, f, cw, rows, gs, n_jobs=3,
                         thresholds=th), base)
    other = E.grow_tree(X, n_codes, kind, miss, y, f, cw, rows,
                        E.GrowSettings(n_classes=3, min_parent=60, min_child=30,
                                       node_k=2, seed=999, stream=7 << 32))
    assert not np.array_equal(other["feature"], base["feature"]) or \
        not np.array_equal(other["map"], base["map"])


def test_random_helpers():
    f = np.ones(1000)
    a = E.bootstrap(666, 3, f, 1000)
    assert a.sum() == 1000 and np.array_equal(a, E.bootstrap(666, 3, f, 1000))
    assert not np.array_equal(a, E.bootstrap(666, 4, f, 1000))
    f[:500] = 0
    assert E.bootstrap(1, 1, f, 1000)[:500].sum() == 0
    s = E.choose_subset(5, 1, 10, 4)
    assert len(set(s)) == 4 and list(s) == sorted(s) and s.max() < 10
