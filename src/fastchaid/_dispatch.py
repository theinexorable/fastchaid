"""Parallel policy (design record, sections 6-8): when to start threads, and how
the work of growing a tree or routing rows is spread over them.

Every path runs the same compiled steps, adding numbers in the same order, so
the result never depends on the path or on ``n_jobs``:

* **sequential**: the whole tree in one compiled call (``Grower.grow_rest``);
  taken when ``n_jobs`` is 1 or the fit is small;
* **level by level**: the nodes of one level are evaluated in parallel
  (small nodes batched into one task; big nodes split into one task per
  predictor, and into row chunks when there are fewer predictors than
  threads), then the level's splits are decided in node order (so
  ``max_nodes`` gives the breadth-first tree), then the rows of the split
  nodes are regrouped in parallel. Once the rest of the tree is small, it is
  finished sequentially in one compiled call.

One thread pool per fit, shut down afterwards (section 7, limit 8). Ctrl+C
sets a cancel flag that every compiled loop checks (limit 9).
"""

import os
import sys
import threading
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass

import numpy as np

from ._native import _entry

#: packed grow settings (the estimators reach compiled code only through here)
GrowSettings = _entry.GrowSettings


@dataclass(frozen=True)
class Thresholds:
    """Work thresholds of the adaptive dispatch, in row x predictor units
    (one unit is one code read while building a table). Measured by
    ``tests/test_bench_dispatch.py`` (Linux x86-64, 15 Dec 2026: about 0.9
    billion units per second and thread, pool start-up 0.3 ms, 13 us per
    task; Windows: 1.1 billion units per second, 1.0 ms start-up with 16
    threads, 9 us per task)."""

    #: below this, a whole fit (or the rest of a tree) runs sequentially
    fit: int = 4_000_000
    #: a node with more work than this gets one task per predictor
    big_node: int = 2_000_000
    #: small nodes are batched into tasks of about this much work
    batch: int = 250_000
    #: rows to route through a tree per prediction task
    predict_rows: int = 50_000


# Measured by tests/test_bench_dispatch.py, 15 Dec 2026. Windows starts a
# thread pool more slowly (1.0 ms with 16 threads, against 0.3 ms on Linux
# with 2), so a fit needs more work there before threads pay off.
#: below this much work a fit runs in the calling thread (well under 1 ms)
INTERRUPTIBLE_WORK = 200_000

DEFAULT_THRESHOLDS = (Thresholds(fit=20_000_000, big_node=2_000_000, batch=200_000)
                      if sys.platform == "win32" else Thresholds())


def cpu_count():
    count = getattr(os, "process_cpu_count", os.cpu_count)()
    return max(1, count or 1)


def n_workers(n_jobs):
    """Threads for ``n_jobs`` (section 6a): None or 1 -> 1; -1 -> all cores;
    -2 -> all but one; k > 0 -> k."""
    if n_jobs is None:
        return 1
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer)):
        raise TypeError(f"n_jobs must be an integer or None, got {n_jobs!r}")
    n_jobs = int(n_jobs)
    if n_jobs == 0:
        raise ValueError("n_jobs must not be 0")
    if n_jobs < 0:
        return max(1, cpu_count() + 1 + n_jobs)
    return n_jobs


# ---------------------------------------------------------------------------
# Running tasks


class _Pool:
    """A thread pool that turns Ctrl+C into a cancel flag for compiled code."""

    def __init__(self, workers, cancel):
        self.executor = ThreadPoolExecutor(max_workers=workers,
                                           thread_name_prefix="fastchaid")
        self.cancel = cancel
        self.workers = workers

    def run(self, calls):
        """Runs ``(function, *args)`` tuples; returns their results in order."""
        if not calls:
            return []
        if len(calls) == 1:
            fn, *args = calls[0]
            return [fn(*args)]
        futures = [self.executor.submit(fn, *args) for fn, *args in calls]
        try:
            done, pending = wait(futures, return_when=FIRST_EXCEPTION)
            if pending:                      # a task failed: stop the others
                self.cancel[0] = 1
                wait(pending)
            return [f.result() for f in futures]
        except BaseException:
            self.cancel[0] = 1
            for f in futures:
                f.cancel()
            wait(futures)
            raise

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)


def _run_interruptibly(fn, cancel):
    """Runs a long compiled call in a helper thread so that Ctrl+C in the main
    thread can set the cancel flag."""
    if threading.current_thread() is not threading.main_thread():
        return fn()
    box = {}

    def target():
        try:
            box["result"] = fn()
        except BaseException as exc:      # handed to the caller below
            box["error"] = exc

    t = threading.Thread(target=target, name="fastchaid-grow", daemon=True)
    t.start()
    try:
        while t.is_alive():
            t.join(0.05)
    except BaseException:
        cancel[0] = 1
        t.join()
        raise
    if "error" in box:
        raise box["error"]
    return box.get("result")


# ---------------------------------------------------------------------------
# Growing one tree


def grow_tree(codes, n_codes, kind, missing_code, y, f, cw, rows, settings,
              use_predictor=None, n_jobs=-1, thresholds=None):
    """Grows one tree; returns the arrays of ``_entry.grow_tree``.

    The result is the same for every ``n_jobs`` and ``thresholds``.
    """
    th = thresholds or DEFAULT_THRESHOLDS
    workers = n_workers(n_jobs)
    cancel = np.zeros(1, dtype=np.int32)
    g = _entry.Grower(codes, n_codes, kind, missing_code, y, f, cw, rows, settings,
                      use_predictor, cancel)
    n_pred = max(1, g.n_used_predictors)
    total = len(g.rows_array) * n_pred
    if workers == 1 or total < th.fit:
        # a fit that is small by this estimate can still run for minutes
        # (exhaustive merging, no size limits), so only tiny ones run in the
        # calling thread, where Ctrl+C cannot reach compiled code
        if total < INTERRUPTIBLE_WORK:
            g.grow_rest()
        else:
            _run_interruptibly(g.grow_rest, cancel)
        return g.result()
    pool = _Pool(workers, cancel)
    try:
        _grow_levels(g, pool, th, n_pred)
    finally:
        pool.close()
    return g.result()


def _grow_levels(g, pool, th, n_pred):
    while True:
        a, b = g.level
        sizes = g.node_sizes(a, b)
        if int(sizes.sum()) * n_pred < th.fit:
            _run_interruptibly(g.grow_rest, pool.cancel)
            return
        g.begin_level()
        work = sizes * n_pred
        big = [a + i for i in np.flatnonzero(work >= th.big_node)]
        big_set = set(big)

        # phase 1: small nodes in batches, big nodes' summaries
        calls, start, acc = [], None, 0
        for node in range(a, b):
            if node in big_set:
                if start is not None:
                    calls.append((g.eval_nodes, start, node))
                    start, acc = None, 0
                calls.append((g.prepare_node, node))
                continue
            if start is None:
                start = node
            acc += int(work[node - a])
            if acc >= th.batch:
                calls.append((g.eval_nodes, start, node + 1))
                start, acc = None, 0
        if start is not None:
            calls.append((g.eval_nodes, start, b))
        results = pool.run(calls)
        worth = {c[1]: r for c, r in zip(calls, results) if c[0] == g.prepare_node}

        # phase 2: big nodes, one task per predictor (or per row chunks)
        if big:
            g.begin_big(big)
            tested = [node for node in big if worth[node]]
            calls, merges = [], []
            for node in tested:
                predictors = g.node_predictors(node)
                n_rows = int(sizes[node - a])
                n_chunks = g.n_chunks(node)
                parts = min(n_chunks, -(-2 * pool.workers // max(1, len(predictors))))
                if parts <= 1 or n_rows * n_pred < 4 * th.big_node:
                    calls += [(g.eval_predictor, node, p) for p in predictors]
                    continue
                for p in predictors:
                    buf = np.empty((n_chunks, g.chunk_table_size(p)))
                    step = -(-n_chunks // parts)
                    calls += [(g.chunk_tables, node, p, c0, min(c0 + step, n_chunks), buf)
                              for c0 in range(0, n_chunks, step)]
                    merges.append((g.eval_from_chunks, node, p, buf))
            pool.run(calls)
            pool.run(merges)
            for node in big:
                g.finish_big(node)

        # phase 3: decide in node order, then regroup rows in parallel
        split = g.decide_level()
        if split:
            big_rows = [n for n in split if sizes[n - a] * 4 >= th.batch]
            small = [n for n in split if sizes[n - a] * 4 < th.batch]
            calls = [(g.partition, n) for n in big_rows]
            if small:
                calls.append((_partition_all, g, small))
            pool.run(calls)
        if not g.next_level():
            return


def _partition_all(g, nodes):
    for node in nodes:
        g.partition(node)


# ---------------------------------------------------------------------------
# Routing rows


def apply(tree, codes, n_codes, n_jobs=-1, thresholds=None):
    """Node where each row stops (see ``_entry.apply``), rows split over
    threads when there are many."""
    th = thresholds or DEFAULT_THRESHOLDS
    codes = np.ascontiguousarray(codes, dtype=np.uint16)
    n = codes.shape[1]
    workers = n_workers(n_jobs)
    args = (tree.feature, tree.first_child, tree.map_offset, tree.map)
    if workers == 1 or n < 2 * th.predict_rows:
        return _entry.apply(*args, codes, n_codes)
    out = np.empty(n, dtype=np.intp)
    step = max(th.predict_rows, -(-n // workers))
    cancel = np.zeros(1, dtype=np.int32)
    pool = _Pool(workers, cancel)
    try:
        pool.run([(_entry.apply, *args, codes, n_codes, out, s, min(s + step, n))
                  for s in range(0, n, step)])
    finally:
        pool.close()
    return out


# ---------------------------------------------------------------------------
# Many trees, and work over row blocks (ensembles)


def grow_many(tasks, n_jobs=-1):
    """Runs tree-growing tasks; each task is called as ``task(n_jobs)`` and
    returns its result. With at least as many tasks as threads, one task per
    thread, each growing sequentially; otherwise the tasks run one after
    another, each using all threads inside its tree (section 8). Results come
    back in task order and do not depend on the path."""
    workers = n_workers(n_jobs)
    if workers == 1 or len(tasks) <= 1:
        return [task(1 if workers == 1 else workers) for task in tasks]
    if len(tasks) < workers:
        return [task(workers) for task in tasks]
    cancel = np.zeros(1, dtype=np.int32)
    pool = _Pool(workers, cancel)
    try:
        return pool.run([(task, 1) for task in tasks])
    finally:
        pool.close()


def map_blocks(fn, n, block, n_jobs=-1):
    """``[fn(start, end) for each block of rows]``, blocks on threads."""
    starts = list(range(0, n, block)) or [0]
    calls = [(fn, s, min(s + block, n)) for s in starts]
    workers = min(n_workers(n_jobs), len(calls))
    if workers <= 1:
        return [fn(*args) for _, *args in calls]
    cancel = np.zeros(1, dtype=np.int32)
    pool = _Pool(workers, cancel)
    try:
        return pool.run(calls)
    finally:
        pool.close()


def apply_trees(trees, codes, n_codes):
    """(n_trees, n) nodes where each row of ``codes`` ends, tree by tree
    (sequential; called inside a row-block task)."""
    codes = np.ascontiguousarray(codes, dtype=np.uint16)
    out = np.empty((len(trees), codes.shape[1]), dtype=np.intp)
    for m, tree in enumerate(trees):
        out[m] = _entry.apply(tree.feature, tree.first_child, tree.map_offset, tree.map,
                              codes, n_codes)
    return out


def bootstrap(seed, stream, f, draws, n=None):
    """Bootstrap counts; f=None draws uniformly from n rows."""
    return _entry.bootstrap(seed, stream, None if f is None else
                            np.ascontiguousarray(f, dtype=np.float64), draws, n)


def choose_subset(seed, stream, p, k):
    return _entry.choose_subset(seed, stream, p, k)


def reroute(tree, codes, n_codes, rows, start, j, k, check_codes=True):
    """Importance re-routing (see ``_entry.reroute``)."""
    return _entry.reroute(tree.feature, tree.first_child, tree.map_offset, tree.map, codes,
                          n_codes, np.ascontiguousarray(rows, dtype=np.intp),
                          np.ascontiguousarray(start, dtype=np.intp), j, k, check_codes)


def jweights(tree, codes, n_codes, rows, start, f, j):
    """Importance weights of all codes of predictor j at once (see
    ``_entry.jweights``)."""
    return _entry.jweights(tree.feature, tree.first_child, tree.n_children, tree.map_offset,
                           tree.map, codes, n_codes,
                           np.ascontiguousarray(rows, dtype=np.intp),
                           np.ascontiguousarray(start, dtype=np.intp),
                           np.ascontiguousarray(f, dtype=np.float64), j)


def run_tasks(calls, n_jobs=-1):
    """Runs ``(function, *args)`` tuples on threads; results in order."""
    workers = min(n_workers(n_jobs), max(1, len(calls)))
    if workers <= 1:
        return [fn(*args) for fn, *args in calls]
    cancel = np.zeros(1, dtype=np.int32)
    pool = _Pool(workers, cancel)
    try:
        return pool.run(calls)
    finally:
        pool.close()
