"""Boosting (SPSS Modeler Algorithms Guide, "Adaptive Boosting" for a
continuous target and "Stagewise Additive Modeling using Multiclass
Exponential loss" (SAMME) for a categorical one; design record, section 10.2).

Records are reweighted through analysis (case) weights. Choices where the
guide is silent (design record, section 10.2, "As built"):
- a model with zero error (a perfect fit) ends boosting, since every later
  round would repeat it; it is kept only if no earlier model was kept;
- models whose error is outside the guide's range are left out of the
  ensemble, but the weights are still updated (the guide: "analysis weights
  are always updated");
- if no model is left, the first one is kept with weight 1.
"""

import math

import numpy as np

from .. import _dispatch
from .._tree import Tree


def fit(est, d, opts, f_eff):
    usable = d.usable
    f = f_eff
    N = float(f.sum())
    base_cw = np.ones(len(f)) if d.cw is None else np.where(usable, d.cw, 0.0)
    w = np.where(usable, base_cw, 0.0)
    w = w / float((w * f).sum())
    settings = _dispatch.GrowSettings(**d.settings_kw)
    n_codes = d.n_codes
    cont = est._target == "continuous"
    C = d.n_classes
    trees, weights, errors = [], [], []
    first = None
    for m in range(opts.M):
        cw_m = np.where(usable, w * N, 1.0)
        arrays = est._grow(d, settings, cw=cw_m)
        tree = Tree(arrays, est._target, d.n_classes)
        if first is None:
            first = tree
        nodes = _dispatch.apply(tree, d.codes, n_codes, n_jobs=est.n_jobs)
        if cont:
            err = np.abs(tree.mean[nodes] - d.y)
            err[~usable] = 0.0
            emax = float(err.max())
            if emax == 0.0:                       # perfect fit
                errors.append(0.0)
                if not trees:
                    trees, weights = [tree], [1.0]
                break
            L = err / emax
            eps = float(np.sum(L * w * f))
            errors.append(eps)
            omega = math.log((1 - eps) / eps) if 0 < eps < 1 else -math.inf
            if eps < 0.5:
                trees.append(tree)
                weights.append(omega)
            if 0 < eps < 1:
                a = w * (eps / (1 - eps)) ** (1 - L)
                w = a / float((a * f).sum())
        else:
            miss = (tree.node_prediction()[nodes] != d.y) & usable
            err = float(np.sum(w * f * miss))
            errors.append(err)
            if err == 0.0:                        # perfect fit
                if not trees:
                    trees, weights = [tree], [1.0]
                break
            omega = math.log((1 - err) / err) + (math.log(C - 1) if C > 1 else -math.inf) \
                if err < 1 else -math.inf
            if omega > 0:
                trees.append(tree)
                weights.append(omega)
            if math.isfinite(omega):
                a = w * np.exp(omega * miss)
                w = a / float((a * f).sum())
    if not trees:
        trees, weights = [first], [1.0]
    return trees, weights, errors
