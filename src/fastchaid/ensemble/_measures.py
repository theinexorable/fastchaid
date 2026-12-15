"""SPSS model measures of an ensemble on its training data (SPSS Modeler
Algorithms Guide, "Bagging Model Measures" and "Boosting Model Measures"):
accuracy (classifier) or R^2 (regressor) of the naive model, the reference
model, the ensemble and each base model, and for bagging the diversity of
the base models. Rows are weighted by their frequency weights."""

import numpy as np

from .. import _dispatch
from .._tree import Tree


def compute(est, d, opts, f_eff):
    usable = d.usable
    cont = est._target == "continuous"
    f = f_eff
    N = float(f.sum())
    y = d.y
    ref = Tree(est._grow(d, _dispatch.GrowSettings(**d.settings_kw)), est._target, d.n_classes)
    M = len(est.trees_)

    def run(nodes, i, s, e):
        u = usable[s:e]
        fb = f[s:e] * u
        yb = y[s:e]
        out = est._tree_outputs(nodes)
        ref_nodes = _dispatch.apply_trees([ref], d.codes[:, s:e], d.n_codes)[0]
        if cont:
            ens = est._combine_block(out, i)
            yb = np.where(u, yb, 0.0)
            return dict(ens=np.sum(fb * (yb - ens) ** 2),
                        ref=np.sum(fb * (yb - ref.mean[ref_nodes]) ** 2),
                        base=np.sum(fb * (yb - out) ** 2, axis=1),
                        div=_div_continuous(out, yb, fb) if M > 1 else 0.0)
        pred = est._combine_block(out, i)[0]
        votes = np.argmax(out, axis=2)                       # (M, b)
        hit = votes == yb
        L = hit.sum(axis=0)
        return dict(ens=np.sum(fb * (pred == yb)),
                    ref=np.sum(fb * (ref.node_prediction()[ref_nodes] == yb)),
                    base=np.sum(fb * hit, axis=1),
                    div=np.sum(fb * L * (M - L)))

    parts = est._run_blocks(d.codes, run)
    tot = {k: sum(p[k] for p in parts) for k in ("ens", "ref", "base", "div")}
    if cont:
        ybar = float(np.sum(f * np.where(usable, y, 0.0)) / N)
        sst = float(np.sum(f * np.where(usable, y - ybar, 0.0) ** 2))

        def r2(sse):
            return 1.0 - sse / sst if sst > 0 else (1.0 if np.all(sse == 0) else 0.0)

        measures = dict(naive=0.0 if sst > 0 else 1.0, reference=float(r2(tot["ref"])),
                        ensemble=float(r2(tot["ens"])),
                        base=np.asarray(r2(np.asarray(tot["base"], float))))
        if opts.kind == "bagging":
            measures["diversity"] = float(tot["div"] / sst) if sst > 0 else 0.0
    else:
        counts = np.bincount(y[usable], weights=f[usable], minlength=d.n_classes)
        measures = dict(naive=float(counts.max() / N), reference=float(tot["ref"] / N),
                        ensemble=float(tot["ens"] / N), base=np.asarray(tot["base"], float) / N)
        if opts.kind == "bagging":
            measures["diversity"] = float(tot["div"] / (N * M * M))
    return measures


def _div_continuous(out, y, f):
    # sum_k f_k [1 / (M (M - 1)) sum_{m != n} (y - yhat_m)(yhat_n - y)]
    M = out.shape[0]
    e = out - y                                   # yhat - y
    s = e.sum(axis=0)
    cross = s * s - (e * e).sum(axis=0)           # sum over m != n of e_m e_n
    return float(np.sum(f * (-cross) / (M * (M - 1))))
