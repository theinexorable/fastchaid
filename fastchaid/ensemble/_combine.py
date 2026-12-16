"""Combining the trees' outputs (SPSS Modeler Algorithms Guide, "Ensembles
Algorithms": scoring of bagging, AdaBoost and SAMME). Every function takes
the outputs of M trees for a block of rows; a tree's output is NaN for rows
it must not vote on (out-of-bag scoring)."""

import numpy as np


def classes(P, rule, weights=None, rng=None):
    """Combines class probabilities P (M, b, C).

    Returns (pred, proba, confidence): pred is the class index (-1 for rows
    without any tree), proba (b, C) the ensemble probabilities, confidence
    the SPSS probability of the predicted class.

    * "voting": each tree votes for its most probable class; the class with
      most votes wins, ties going to the class with the highest mean
      probability among its voters (SPSS), then the lower class. proba = vote
      shares; confidence = mean probability of the winner among its voters.
    * "highest_probability": the single most confident tree decides; proba =
      that tree's probabilities.
    * "highest_mean_probability": the mean of the trees' probabilities.
    * "samme": votes weighted by the trees' model weights; ties at random
      (rng); proba = weighted vote shares; confidence = SAMME's weighted mean
      probability of the winner among its voters.
    """
    M, b, C = P.shape
    valid = ~np.isnan(P[:, :, 0]) if M else np.zeros((0, b), bool)
    n_valid = valid.sum(axis=0)
    none = n_valid == 0
    rows = np.arange(b)
    if rule == "highest_mean_probability":
        mean = np.nansum(P, axis=0) / np.maximum(n_valid, 1)[:, None]
        pred = np.argmax(mean, axis=1)
        proba, conf = mean, mean[rows, pred]
    elif rule == "highest_probability":
        Q = np.where(valid[:, :, None], P, -1.0).transpose(1, 0, 2).reshape(b, M * C)
        idx = np.argmax(Q, axis=1)                   # first maximum: lowest tree, class
        m, pred = idx // C, idx % C
        proba = P[m, rows] if M else np.zeros((b, C))
        conf = Q[rows, idx] if M else np.zeros(b)
    elif rule in ("voting", "samme"):
        w = np.ones(M) if weights is None else np.asarray(weights, dtype=float)
        vote = np.argmax(np.where(valid[:, :, None], P, -np.inf), axis=2)
        hot = (vote[:, :, None] == np.arange(C)) & valid[:, :, None]
        hw = hot * w[:, None, None]
        tally = hw.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_voters = np.where(hot, np.nan_to_num(P) * w[:, None, None], 0).sum(axis=0) \
                / tally
        top = tally >= tally.max(axis=1, keepdims=True)
        if rule == "voting":
            pred = np.argmax(np.where(top, np.nan_to_num(mean_voters, nan=-1.0), -np.inf),
                             axis=1)
        else:
            r = rng.random((b, C)) if rng is not None else np.zeros((b, C))
            pred = np.argmax(np.where(top, r, -1.0), axis=1)
        total = tally.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            proba = tally / total
        conf = mean_voters[rows, pred]
    else:  # pragma: no cover - checked by the estimators
        raise ValueError(rule)
    pred = np.where(none, -1, pred)
    proba = np.where(none[:, None], np.nan, proba)
    conf = np.where(none, np.nan, conf)
    return pred, proba, conf


def values(V, rule, weights=None):
    """Combines predicted values V (M, b): "mean", "median", or the SPSS
    AdaBoost "weighted_median" (the smallest value whose cumulative model
    weight reaches half the total). NaN for rows without any tree."""
    M, b = V.shape
    valid = ~np.isnan(V)
    out = np.full(b, np.nan)
    has = valid.any(axis=0)
    if not has.any():
        return out
    Vh = V[:, has]
    if rule == "mean":
        out[has] = np.nanmean(Vh, axis=0)
    elif rule == "median":
        out[has] = np.nanmedian(Vh, axis=0)
    elif rule == "weighted_median":
        w = np.asarray(weights, dtype=float)
        order = np.argsort(np.where(np.isnan(Vh), np.inf, Vh), axis=0, kind="stable")
        sv = np.take_along_axis(Vh, order, axis=0)
        sw = np.where(np.isnan(sv), 0.0, w[order])
        cum = np.cumsum(sw, axis=0)
        i = np.argmax(cum >= 0.5 * cum[-1], axis=0)
        out[has] = sv[i, np.arange(sv.shape[1])]
    else:  # pragma: no cover
        raise ValueError(rule)
    return out
