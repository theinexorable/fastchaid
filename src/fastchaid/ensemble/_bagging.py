"""Bagging (SPSS Modeler Algorithms Guide, "Bootstrap Aggregation"),
extended with random predictor subsets, and out-of-bag scoring (design
record, sections 10.1 and 10.5)."""

import numpy as np

from .. import _dispatch
from .._tree import Tree
from . import _base, _combine


def fit(est, d, opts, f_eff):
    """Grows opts.M trees on bootstrap replicates; returns (trees, weights,
    in-bag bits per tree)."""
    draws = max(1, int(round(float(f_eff.sum()))))
    n = len(f_eff)
    # all rows usable with weight 1: uniform draws, no weighted search
    f_draw = None if bool(np.all(f_eff == 1.0)) else f_eff

    def task(m):
        def run(n_jobs):
            fm = _dispatch.bootstrap(opts.seed, _base.stream(_base.TAG_BOOTSTRAP, m), f_draw,
                                     draws, n)
            rows = np.flatnonzero(fm > 0)
            use, extra = None, {}
            if opts.k is not None and opts.scope == "tree":
                use = np.zeros(opts.P, dtype=np.uint8)
                use[_dispatch.choose_subset(opts.seed, _base.stream(_base.TAG_TREE_SUBSET, m),
                                            opts.P, opts.k)] = 1
            elif opts.k is not None:
                extra = dict(node_k=opts.k, seed=opts.seed,
                             stream=_base.stream(_base.TAG_NODE_SUBSET, m))
            settings = _dispatch.GrowSettings(**d.settings_kw, **extra)
            arrays = est._grow(d, settings, f=fm, rows=rows, use_predictor=use, n_jobs=n_jobs)
            return Tree(arrays, est._target, d.n_classes), np.packbits(fm > 0)
        return run

    results = _dispatch.grow_many([task(m) for m in range(opts.M)], est.n_jobs)
    trees = [r[0] for r in results]
    inbag = [r[1] for r in results]
    assert all(len(b) == (n + 7) // 8 for b in inbag)
    return trees, np.ones(opts.M), inbag


def out_of_bag(est, d, opts, f_eff, inbag):
    """Each usable row predicted by the trees that left it out."""
    codes = d.codes
    n = codes.shape[1]
    usable = d.usable

    def run(nodes, i, s, e):
        out = est._tree_outputs(nodes).astype(float, copy=True)
        lo, hi = s // 8, (e + 7) // 8
        for m, bits in enumerate(inbag):
            seen = np.unpackbits(bits[lo:hi])[: e - s].astype(bool) | ~usable[s:e]
            out[m][seen] = np.nan
        if est._target == "continuous":
            return _combine.values(out, opts.rule)
        return _combine.classes(out, opts.rule)

    parts = est._run_blocks(codes, run)
    y_raw = np.asarray(d.y_raw)
    w = f_eff
    if est._target == "continuous":
        pred = np.concatenate(parts)
        est.oob_prediction_ = pred
        has = ~np.isnan(pred) & usable
        y_true = d.y[has]
        y_pred = pred[has]
    else:
        idx = np.concatenate([p[0] for p in parts])
        est.oob_decision_function_ = np.concatenate([p[1] for p in parts])
        has = (idx >= 0) & usable
        y_true = y_raw[has]
        y_pred = est.classes_[idx[has]]
    if not has.any():
        est.oob_score_ = np.nan
        return
    if callable(opts.oob):
        est.oob_score_ = float(opts.oob(y_true, y_pred))
    elif est._target == "continuous":
        est.oob_score_ = _r2(y_true, y_pred, w[has])
    else:
        est.oob_score_ = float(np.average(y_true == y_pred, weights=w[has]))


def _r2(y, pred, w):
    ss_tot = np.sum(w * (y - np.average(y, weights=w)) ** 2)
    ss_res = np.sum(w * (y - pred) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else (1.0 if ss_res == 0 else 0.0)
