"""Measures the dispatch thresholds of section 8 on this machine (``pytest
--benchmark``) and reports values for ``_dispatch.Thresholds``; the built-in
values are updated from these reports by hand (Windows and Linux)."""

import time

import numpy as np
import pytest
from conftest import record

pytestmark = pytest.mark.benchmark


def test_dispatch_thresholds():
    from fastchaid import _dispatch as D
    from fastchaid._native import _entry as E

    workers = max(2, D.cpu_count())
    # pool start-up and per-task overhead
    t0 = time.perf_counter()
    for _ in range(20):
        pool = D._Pool(workers, np.zeros(1, dtype=np.int32))
        pool.run([(lambda: None,) for _ in range(workers)])
        pool.close()
    pool_s = (time.perf_counter() - t0) / 20
    pool = D._Pool(workers, np.zeros(1, dtype=np.int32))
    t0 = time.perf_counter()
    pool.run([(lambda: None,) for _ in range(2000)])
    task_s = (time.perf_counter() - t0) / 2000
    pool.close()

    # sequential work rate: row x predictor units per second
    rng = np.random.default_rng(0)
    n, P = 200_000, 20
    X = rng.integers(0, 10, (P, n)).astype(np.uint16)
    y = ((X[0] > 4) + rng.random(n) > 1).astype(np.int32)
    args = (X, np.full(P, 12, np.int32), np.zeros(P, np.int32), np.full(P, 10, np.int32), y,
            None, None, np.arange(n))
    gs = E.GrowSettings(n_classes=2, max_depth=0)          # the root only: one pass
    t0 = time.perf_counter()
    for _ in range(5):
        E.grow_tree(*args, E.GrowSettings(n_classes=2, max_depth=1))
    root_s = (time.perf_counter() - t0) / 5
    rate = n * P * 2 / root_s                               # root + its children's level
    del gs
    # thresholds: a fit is worth threads when its work takes 20x the pool start-up;
    # a node gets one task per predictor when each task's work is 10x the task
    # overhead; small nodes are batched into tasks of 20x the overhead
    record(benchmark="dispatch", workers=workers, pool_start_ms=round(pool_s * 1e3, 3),
           task_us=round(task_s * 1e6, 2), units_per_s=round(rate),
           suggested_fit=int(rate * pool_s * 20), suggested_big_node=int(rate * task_s * 10 * P),
           suggested_batch=int(rate * task_s * 20), built_in=str(D.DEFAULT_THRESHOLDS))
