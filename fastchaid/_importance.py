"""Predictor importance for single trees and ensembles (design record,
sections 9.2a and 11).

* **Chi-square importance (CSI)**, ``feature_importances_``: per split,
  max(0, X^2 - df) / N (categorical target; X^2 is the split's own statistic:
  Pearson, likelihood ratio or row-effects H^2) or
  max(0, SS_between - df1 * MS_within) / SS_total,root (continuous target),
  summed per predictor and normalised to 1. Ensembles average the trees'
  normalised CSI over trees with at least one split (boosting: weighted by
  model weight), renormalised.
* **Exact variance-based importance**, ``predictor_importance``:
  S_j = V(E(f | X_j)) / V(f), where E(f | X_j = g) is the mean prediction over
  the training rows with predictor j set to g, for every category / bin g of
  j, weighted by g's share of rows (frequency weights); classifier: f is each
  class's probability, S_j averaged over the classes; normalised to 1. Only
  the rows whose path meets a split on j are re-routed, from their topmost
  such split, in compiled code; the (tree, predictor) batches run on threads.
"""

import numpy as np

from . import _dispatch


# ---------------------------------------------------------------------------
# CSI


def tree_csi(tree, n_features):
    """(normalised CSI of one tree, whether it has a split)."""
    out = np.zeros(n_features)
    split = np.flatnonzero(tree.feature >= 0)
    if len(split) == 0:
        return out, False
    if tree.target == "continuous":
        sst = tree.value[0, 2]
        ssb = tree.split_stat("ss_between")[split]
        ssw = tree.split_stat("ss_within")[split]
        df1 = tree.split_stat("df")[split]
        df2 = tree.split_stat("df2")[split]
        msw = np.divide(ssw, df2, out=np.zeros_like(ssw), where=df2 > 0)
        contrib = np.maximum(0.0, ssb - df1 * msw) / sst if sst > 0 else np.zeros(len(split))
    else:
        n = tree.n_node_samples[0]
        contrib = np.maximum(0.0, tree.split_stat("stat")[split]
                             - tree.split_stat("df")[split]) / n
    np.add.at(out, tree.feature[split], contrib)
    total = out.sum()
    return (out / total if total > 0 else out), True


def csi(trees, n_features, weights=None):
    weights = np.ones(len(trees)) if weights is None else np.asarray(weights, dtype=float)
    acc = np.zeros(n_features)
    total = 0.0
    for tree, w in zip(trees, weights):
        values, has = tree_csi(tree, n_features)
        if has:
            acc += w * values
            total += w
    if total <= 0:
        return acc
    acc /= total
    s = acc.sum()
    return acc / s if s > 0 else acc


# ---------------------------------------------------------------------------
# Exact variance-based importance


def topmost_split(tree, j):
    """For every node: its topmost ancestor-or-self that splits on j, or -1."""
    return _TreeInfo(tree).top(j)


class _TreeInfo:
    """Per-tree arrays shared by the importance of all predictors, computed
    level by level (nodes are numbered breadth first, parents first)."""

    def __init__(self, tree):
        self.tree = tree
        nn = tree.node_count
        self.depth = tree.depth
        self.levels = [np.flatnonzero(tree.depth == d) for d in range(int(tree.depth.max()) + 1)]
        self._top = {}

    def top(self, j):
        if j not in self._top:
            t = self.tree
            top = np.where(t.feature == j, np.arange(t.node_count), -1)
            for nodes in self.levels[1:]:
                parent_top = top[t.parent[nodes]]
                top[nodes] = np.where(parent_top >= 0, parent_top, top[nodes])
            self._top[j] = top
        return self._top[j]

    def branching_cost(self, j):
        t = self.tree
        cost = np.ones(t.node_count)
        for nodes in reversed(self.levels[:-1]):
            split = nodes[t.feature[nodes] >= 0]
            for v in split:
                kids = cost[t.first_child[v]:t.first_child[v] + t.n_children[v]]
                cost[v] = 1 + (kids.sum() if t.feature[v] == j else kids.max())
        return float(cost.max())

    def code_paths(self, j, K):
        t = self.tree
        nn = t.node_count
        cpath = np.ones((nn, K), dtype=bool)
        stop = np.zeros((nn, K), dtype=bool)
        jn = np.flatnonzero(t.feature == j)
        if len(jn) == 0:
            return cpath, stop
        maps = t.map[t.map_offset[jn][:, None] + np.arange(K)]      # (|jn|, K)
        stop[jn] = maps < 0
        cond = np.ones((nn, K), dtype=bool)
        for row, v in enumerate(jn):
            kids = np.arange(t.first_child[v], t.first_child[v] + t.n_children[v])
            cond[kids] = maps[row][None, :] == np.arange(len(kids))[:, None]
        for nodes in self.levels[1:]:
            cpath[nodes] = cpath[t.parent[nodes]] & cond[nodes]
        return cpath, stop


def predictor_importance(trees, outputs, codes, rows, f, n_codes, n_jobs=-1,
                         combined=None):
    """Exact variance-based importance.

    Parameters
    ----------
    trees : list of Tree
    outputs : list of arrays
        Per tree, the node outputs f is linear in: (nodes, C) or (nodes,),
        already multiplied by the tree's share of the combined prediction.
        None when the combination is not linear (``combined`` is used).
    codes : uint16 array (P, n); rows : the training rows; f : their
        frequency weights (None: 1).
    combined : callable or None
        For non-linear combinations: ``combined(node_matrix)`` -> combined
        prediction of the rows, from a (M, m) matrix of nodes.
    """
    P = codes.shape[0]
    X = np.ascontiguousarray(codes[:, rows])
    m = X.shape[1]
    fw = np.ones(m) if f is None else np.asarray(f, dtype=float)[rows]
    N = float(fw.sum())
    if m == 0 or N <= 0:
        return np.zeros(P)
    base = np.stack([_dispatch.apply_trees([t], X, n_codes)[0] for t in trees])   # (M, m)
    if outputs is not None:
        F = sum(out[base[i]] for i, out in enumerate(outputs))
    else:
        F = _blocks(combined, base)
    F2 = F.reshape(m, -1)
    mean_f = fw @ F2 / N
    var_f = fw @ (F2 - mean_f) ** 2 / N                       # per output column
    if not (var_f > 1e-15 * np.maximum(1.0, mean_f ** 2)).any():
        return np.zeros(P)

    shares = [np.bincount(X[j], weights=fw, minlength=n_codes[j]) / N for j in range(P)]
    used = [sorted({int(p) for t in trees for p in t.feature[t.feature >= 0]})]
    used = used[0]

    # E(f | X_j = k) up to a constant per j: only re-routed rows change
    if outputs is not None:
        calls = []
        for i, t in enumerate(trees):
            info = _TreeInfo(t)
            for j in sorted(set(int(p) for p in t.feature[t.feature >= 0])):
                calls.append((_tree_batch, info, outputs[i], X, n_codes, base[i], fw, j,
                              shares[j]))
        results = _dispatch.run_tasks(calls, n_jobs)
        E = {j: 0.0 for j in used}
        for (_, t, _o, _x, _n, _b, _f, j, _s), A in zip(calls, results):
            E[j] = E[j] + A
    else:
        calls = [(_combined_batch, trees, X, n_codes, base, fw, j, shares[j], combined)
                 for j in used]
        E = dict(zip(used, _dispatch.run_tasks(calls, n_jobs)))

    S = np.zeros(P)
    keep = var_f > 1e-15 * np.maximum(1.0, mean_f ** 2)
    for j in used:
        share = shares[j]
        Ej = np.asarray(E[j], dtype=float).reshape(len(share), -1) / N
        present = share > 0
        w = share[present]
        Ep = Ej[present]
        Ebar = w @ Ep / w.sum()
        var_g = w @ (Ep - Ebar) ** 2 / w.sum()
        S[j] = float(np.mean(var_g[keep] / var_f[keep]))
    total = S.sum()
    return S / total if total > 0 else S


def _tree_batch(info, out, X, n_codes, base, fw, j, share):
    """Per code k of predictor j: sum over the re-routed rows of f x output
    (the other rows' contribution does not depend on k).

    All codes at once: each re-routed row is followed once, branching at the
    nodes that split on j (compiled ``jweights``); a code's sum then only
    needs which branches it takes at those nodes (``cpath``). Falls back to
    routing every row once per code when branching would cost more."""
    tree = info.tree
    top = info.top(j)[base]
    aff = np.flatnonzero(top >= 0)
    width = out.shape[1] if out.ndim == 2 else 1
    out2 = out.reshape(len(out), width)
    K = len(share)
    A = np.zeros((K, width))
    if len(aff) == 0:
        return A
    start = top[aff]
    fa = fw[aff]
    if info.branching_cost(j) > 4 * K:
        for k in np.flatnonzero(share > 0):
            nodes = _dispatch.reroute(tree, X, n_codes, aff, start, j, int(k), check_codes=False)
            A[k] = fa @ out2[nodes]
        return A
    w_end, w_jstop = _dispatch.jweights(tree, X, n_codes, aff, start, fa, j)
    cpath, stop = info.code_paths(j, K)
    A = (cpath * w_end[:, None]).T @ out2 + ((cpath & stop) * w_jstop[:, None]).T @ out2
    A[share <= 0] = 0.0
    return A


def _combined_batch(trees, X, n_codes, base, fw, j, share, combined):
    """Per code k of predictor j: sum over all rows of f x the combined
    prediction with every tree re-routed."""
    tops = [_TreeInfo(t).top(j)[base[i]] for i, t in enumerate(trees)]
    out = None
    for k in np.flatnonzero(share > 0):
        nodes = base.copy()
        for i, t in enumerate(trees):
            aff = np.flatnonzero(tops[i] >= 0)
            if len(aff):
                nodes[i, aff] = _dispatch.reroute(t, X, n_codes, aff, tops[i][aff], j, int(k),
                                                  check_codes=False)
        F2 = _blocks(combined, nodes).reshape(len(fw), -1)
        if out is None:
            out = np.zeros((len(share), F2.shape[1]))
        out[k] = fw @ F2
    if out is None:
        out = np.zeros((len(share), 1))
    return out


def _blocks(combined, nodes, block=32768):
    parts = [combined(nodes[:, s:s + block]) for s in range(0, nodes.shape[1], block)]
    return np.concatenate(parts) if parts else np.zeros(0)
