"""Build step 2: the statistical tests of CHAID (_stats).

References, independent of the code under test:
- scipy's chi2_contingency and f_oneway (no case weights);
- maximum-likelihood fits of the corresponding Poisson log-linear models by
  iteratively reweighted least squares (case weights enter as the offset
  log(1 / wbar_ij)); the SPSS guide's iterative procedures converge to these
  fits, so with a tight convergence tolerance they must agree;
- the SPSS guide's F-test formula evaluated directly on raw records.
"""

import math

import numpy as np
import pytest
from scipy import stats

from fastchaid._native import _stats as s

TIGHT = dict(eps=1e-11, max_iter=100000)


# --------------------------------------------------------------------------
# Independent reference: Poisson log-linear model fitted by IRLS


def poisson_fit(n, offset, columns):
    """Fitted means of log m = offset + X beta (cells with offset -inf excluded)."""
    y = n.ravel()
    X = np.column_stack(columns)
    off = offset.ravel()
    mu = np.maximum(y, 0.5)                      # start
    eta = np.log(mu)
    for _ in range(200):
        z = eta - off + (y - mu) / mu
        sw = np.sqrt(mu)
        beta, *_ = np.linalg.lstsq(X * sw[:, None], z * sw, rcond=None)
        eta_new = off + X @ beta
        mu = np.exp(eta_new)
        if np.max(np.abs(eta_new - eta)) < 1e-13:
            break
        eta = eta_new
    return mu.reshape(n.shape)


def inverse_wbar(n, w):
    if w is None:
        return np.ones_like(n)
    iw = np.where((n > 0) & (w > 0), n / np.where(w > 0, w, 1), n.sum() / w.sum())
    return iw


def mle_independence(n, w=None):
    I, J = n.shape
    rows = np.repeat(np.eye(I), J, axis=0)
    cols = np.tile(np.eye(J), (I, 1))
    return poisson_fit(n, np.log(inverse_wbar(n, w)), [rows, cols])


def mle_row_effects(n, scores, w=None):
    I, J = n.shape
    wt = n if w is None else w
    wcol = wt.sum(axis=0)
    d = np.asarray(scores, float) - (wcol @ np.asarray(scores, float)) / wcol.sum()
    rows = np.repeat(np.eye(I), J, axis=0)
    cols = np.tile(np.eye(J), (I, 1))
    slopes = rows * np.tile(d, I)[:, None]
    return poisson_fit(n, np.log(inverse_wbar(n, w)), [rows, cols, slopes])


def random_table(rng, I, J, low=1, high=40):
    return rng.integers(low, high, size=(I, J)).astype(float)


# --------------------------------------------------------------------------
# Pearson and likelihood-ratio chi-square, no case weights


@pytest.mark.parametrize("seed", range(20))
def test_chi2_matches_scipy(seed):
    rng = np.random.default_rng(seed)
    n = random_table(rng, rng.integers(2, 8), rng.integers(2, 6))
    for kind, lam in [("pearson", "pearson"), ("lr", "log-likelihood")]:
        stat, p, dof, expected = stats.chi2_contingency(n, correction=False, lambda_=lam)
        res = s._test_chi2(n, kind=kind)
        assert res["stat"] == pytest.approx(stat, rel=1e-12)
        assert res["df"] == dof
        assert res["logp"] == pytest.approx(math.log(p), rel=1e-10)
        np.testing.assert_allclose(res["expected"], expected, rtol=1e-13)
        assert res["iterations"] == 0          # closed form


def test_chi2_zero_cells_and_empty_rows_columns():
    n = np.array([[10.0, 0.0, 5.0, 0.0],
                  [0.0, 0.0, 0.0, 0.0],             # empty row
                  [3.0, 0.0, 12.0, 0.0]])           # columns 1 and 3 empty
    sub = n[[0, 2]][:, [0, 2]]
    for kind, lam in [("pearson", "pearson"), ("lr", "log-likelihood")]:
        stat, p, dof, _ = stats.chi2_contingency(sub, correction=False, lambda_=lam)
        res = s._test_chi2(n, kind=kind)
        assert res["stat"] == pytest.approx(stat, rel=1e-12)
        assert res["df"] == dof == 1             # only rows / columns with data count
        assert res["logp"] == pytest.approx(math.log(p), rel=1e-10)


def test_chi2_df_from_node_columns():
    # Kass's pairwise merge test: df from the target categories present in the
    # node (df_cols), even if one is absent from the two categories compared.
    n = np.array([[8.0, 2.0, 0.0], [3.0, 7.0, 0.0]])
    res = s._test_chi2(n, df_cols=3)
    assert res["df"] == 2
    assert res["stat"] == pytest.approx(s._test_chi2(n)["stat"])
    assert res["logp"] == pytest.approx(s._test_chi2_logsf(res["stat"], 2))


def test_chi2_single_row_or_column_is_not_testable():
    for n in [np.array([[5.0, 7.0, 1.0]]), np.array([[5.0], [7.0]]),
              np.array([[5.0, 7.0], [0.0, 0.0]])]:
        res = s._test_chi2(n)
        assert res["df"] == 0 and res["logp"] == 0.0


def test_chi2_empty_table():
    res = s._test_chi2(np.zeros((2, 3)))
    assert res["stat"] == 0.0 and res["logp"] == 0.0


# --------------------------------------------------------------------------
# Case weights (iterative expected frequencies)


@pytest.mark.parametrize("seed", range(15))
def test_case_weights_reach_the_maximum_likelihood_fit(seed):
    rng = np.random.default_rng(100 + seed)
    I, J = rng.integers(2, 7), rng.integers(2, 6)
    n = random_table(rng, I, J)
    w = n * rng.uniform(0.2, 5.0, size=(I, J))       # average case weight varies by cell
    res = s._test_chi2(n, w, **TIGHT)
    assert res["iterations"] > 0
    np.testing.assert_allclose(res["expected"], mle_independence(n, w), rtol=1e-9)
    m = np.array(res["expected"])
    np.testing.assert_allclose(m.sum(axis=1), n.sum(axis=1), rtol=1e-10)   # margins fitted
    np.testing.assert_allclose(m.sum(axis=0), n.sum(axis=0), rtol=1e-10)


def test_equal_case_weights_change_nothing():
    rng = np.random.default_rng(7)
    n = random_table(rng, 4, 3)
    plain = s._test_chi2(n)
    for c in [1.0, 0.25, 7.5]:
        res = s._test_chi2(n, n * c)
        np.testing.assert_allclose(res["expected"], plain["expected"], rtol=1e-12)
        assert res["stat"] == pytest.approx(plain["stat"], rel=1e-12)


def test_case_weights_scale_free():
    rng = np.random.default_rng(8)
    n = random_table(rng, 3, 4)
    w = n * rng.uniform(0.5, 2.0, size=n.shape)
    a = s._test_chi2(n, w, **TIGHT)
    b = s._test_chi2(n, 10.0 * w, **TIGHT)
    np.testing.assert_allclose(a["expected"], b["expected"], rtol=1e-9)


def test_case_weights_empty_cell_uses_overall_average_weight():
    n = np.array([[10.0, 0.0], [4.0, 6.0]])
    w = np.array([[20.0, 0.0], [8.0, 12.0]])          # every record has weight 2
    res = s._test_chi2(n, w, **TIGHT)
    np.testing.assert_allclose(res["expected"], s._test_chi2(n)["expected"], rtol=1e-9)


def test_case_weights_convergence_flag():
    rng = np.random.default_rng(9)
    n = random_table(rng, 4, 4)
    w = n * rng.uniform(0.2, 5.0, size=n.shape)
    assert s._test_chi2(n, w, eps=1e-12, max_iter=1)["iterations"] == -1
    assert s._test_chi2(n, w)["iterations"] > 0                  # default eps 1e-3


# --------------------------------------------------------------------------
# Ordinal target: row-effects model


@pytest.mark.parametrize("seed", range(15))
def test_row_effects_reach_the_maximum_likelihood_fit(seed):
    rng = np.random.default_rng(200 + seed)
    I, J = rng.integers(2, 6), rng.integers(3, 6)
    n = random_table(rng, I, J)
    scores = np.arange(1, J + 1, dtype=float)
    res = s._test_row_effects(n, scores, **TIGHT)
    m_row, m_ind = mle_row_effects(n, scores), mle_independence(n)
    np.testing.assert_allclose(res["expected_row"], m_row, rtol=1e-8)
    np.testing.assert_allclose(res["expected_ind"], m_ind, rtol=1e-12)
    h2 = 2 * np.sum(m_row * np.log(m_row / m_ind))
    assert res["stat"] == pytest.approx(h2, rel=1e-7, abs=1e-10)
    assert res["df"] == I - 1
    assert res["logp"] == pytest.approx(s._test_chi2_logsf(res["stat"], I - 1))


@pytest.mark.parametrize("seed", range(8))
def test_row_effects_with_case_weights_and_scores(seed):
    rng = np.random.default_rng(300 + seed)
    I, J = rng.integers(2, 5), rng.integers(3, 6)
    n = random_table(rng, I, J)
    w = n * rng.uniform(0.3, 3.0, size=(I, J))
    scores = np.cumsum(rng.uniform(0.5, 3.0, size=J))          # unequal spacing
    res = s._test_row_effects(n, scores, w, **TIGHT)
    np.testing.assert_allclose(res["expected_row"], mle_row_effects(n, scores, w), rtol=1e-8)
    np.testing.assert_allclose(res["expected_ind"], mle_independence(n, w), rtol=1e-9)


def test_row_effects_default_tolerance_is_close():
    rng = np.random.default_rng(11)
    n = random_table(rng, 4, 5, 5, 60)
    loose = s._test_row_effects(n, [1, 2, 3, 4, 5])            # eps = 1e-3, as SPSS
    tight = s._test_row_effects(n, [1, 2, 3, 4, 5], **TIGHT)
    assert loose["stat"] == pytest.approx(tight["stat"], rel=1e-3)


def test_row_effects_no_order_effect_gives_zero():
    # Rows with identical distributions: the row-effects model adds nothing.
    n = np.array([[10.0, 20.0, 30.0], [20.0, 40.0, 60.0]])
    res = s._test_row_effects(n, [1, 2, 3], **TIGHT)
    assert res["stat"] == pytest.approx(0.0, abs=1e-12)
    assert res["logp"] == pytest.approx(0.0, abs=1e-12)


def test_row_effects_detects_ordered_shift():
    n = np.array([[30.0, 15.0, 5.0], [5.0, 15.0, 30.0]])
    res = s._test_row_effects(n, [1, 2, 3])
    assert res["df"] == 1 and res["logp"] < math.log(1e-6)


def test_row_effects_equal_scores_cannot_test_order():
    n = np.array([[30.0, 15.0, 5.0], [5.0, 15.0, 30.0]])
    res = s._test_row_effects(n, [2, 2, 2], **TIGHT)
    assert res["stat"] == pytest.approx(0.0, abs=1e-12)


# --------------------------------------------------------------------------
# Continuous target: ANOVA F test


def summaries(groups, w=None, f=None):
    """(W, mean, M2, N) per group from raw values y, case weights w, frequencies f."""
    W, mean, M2, N = [], [], [], []
    for g, y in enumerate(groups):
        y = np.asarray(y, float)
        wg = np.ones_like(y) if w is None else np.asarray(w[g], float)
        fg = np.ones_like(y) if f is None else np.asarray(f[g], float)
        wf = wg * fg
        mu = (wf * y).sum() / wf.sum()
        W.append(wf.sum()); mean.append(mu); M2.append((wf * (y - mu) ** 2).sum()); N.append(fg.sum())
    return [np.array(v, float) for v in (W, mean, M2, N)]


def guide_f(groups, w, f):
    """The SPSS guide's F statistic and degrees of freedom, straight from the formula."""
    y = np.concatenate(groups); ww = np.concatenate(w); ff = np.concatenate(f)
    g = np.concatenate([[i] * len(v) for i, v in enumerate(groups)])
    I = len(groups)
    ybar = (ww * ff * y).sum() / (ww * ff).sum()
    yi = np.array([(ww * ff * y)[g == i].sum() / (ww * ff)[g == i].sum() for i in range(I)])
    num = (ww * ff * (yi[g] - ybar) ** 2).sum() / (I - 1)
    nf = ff.sum()
    den = (ww * ff * (y - yi[g]) ** 2).sum() / (nf - I)
    return num / den, I - 1, nf - I


@pytest.mark.parametrize("seed", range(10))
def test_anova_matches_scipy(seed):
    rng = np.random.default_rng(400 + seed)
    groups = [rng.normal(rng.normal(), 1.0, size=rng.integers(2, 30)) for _ in range(rng.integers(2, 6))]
    F, p = stats.f_oneway(*groups)
    res = s._test_anova(*summaries(groups))
    assert res["stat"] == pytest.approx(F, rel=1e-11)
    assert res["logp"] == pytest.approx(math.log(p), rel=1e-9)
    assert res["df1"] == len(groups) - 1
    assert res["df2"] == sum(map(len, groups)) - len(groups)


@pytest.mark.parametrize("seed", range(10))
def test_anova_with_case_and_frequency_weights(seed):
    rng = np.random.default_rng(500 + seed)
    groups = [rng.normal(rng.normal(), 2.0, size=rng.integers(3, 25)) for _ in range(rng.integers(2, 5))]
    w = [rng.uniform(0.1, 4.0, size=len(gr)) for gr in groups]
    f = [rng.integers(1, 5, size=len(gr)).astype(float) for gr in groups]
    F, d1, d2 = guide_f(groups, w, f)
    res = s._test_anova(*summaries(groups, w, f))
    assert res["stat"] == pytest.approx(F, rel=1e-10)
    assert (res["df1"], res["df2"]) == (d1, d2)
    assert res["logp"] == pytest.approx(s._test_f_logsf(F, d1, d2), rel=1e-12)


def test_frequency_weights_equal_repeated_records():
    rng = np.random.default_rng(12)
    groups = [rng.normal(size=8), rng.normal(1.0, size=6), rng.normal(0.5, size=9)]
    f = [rng.integers(1, 4, size=len(g)).astype(float) for g in groups]
    expanded = [np.repeat(g, fg.astype(int)) for g, fg in zip(groups, f)]
    a = s._test_anova(*summaries(groups, f=f))
    b = s._test_anova(*summaries(expanded))
    for key in ["stat", "df1", "df2", "logp"]:
        assert a[key] == pytest.approx(b[key], rel=1e-11)


def test_anova_edge_cases():
    one = s._test_anova(*summaries([[1.0, 2.0, 3.0]]))
    assert one["df1"] == 0 and one["logp"] == 0.0
    constant = s._test_anova(*summaries([[1.0, 1.0], [2.0, 2.0]]))
    assert constant["stat"] == math.inf and constant["logp"] == -math.inf
    same = s._test_anova(*summaries([[1.0, 1.0], [1.0, 1.0]]))
    assert same["stat"] == 0.0 and same["logp"] == 0.0
    singletons = s._test_anova(*summaries([[1.0], [2.0]]))        # df2 = 0
    assert singletons["logp"] == 0.0
    empty = summaries([[1.0, 2.0], [3.0, 5.0], [4.0]])
    empty[0][1] = 0.0                                              # second group has no weight
    res = s._test_anova(*empty)
    assert res["df1"] == 1


def test_anova_split_statistics_for_csi():
    groups = [[1.0, 2.0, 3.0], [4.0, 6.0], [10.0, 11.0, 12.0, 13.0]]
    res = s._test_anova(*summaries(groups))
    y = np.concatenate(groups)
    sst = ((y - y.mean()) ** 2).sum()
    assert res["ss_between"] + res["ss_within"] == pytest.approx(sst, rel=1e-13)


def test_moments_combine_equals_pooled():
    rng = np.random.default_rng(13)
    a, b = rng.normal(5, 2, size=17), rng.normal(-3, 1, size=11)
    wa, wb = rng.uniform(0.5, 2, size=17), rng.uniform(0.5, 2, size=11)
    (Wa,), (ma,), (Ma,), (Na,) = summaries([a], [wa])
    (Wb,), (mb,), (Mb,), (Nb,) = summaries([b], [wb])
    (Wp,), (mp_,), (Mp,), (Np,) = summaries([np.r_[a, b]], [np.r_[wa, wb]])
    W, mean, M2, N = s._test_moments_combine(Wa, ma, Ma, Na, Wb, mb, Mb, Nb)
    assert (W, N) == pytest.approx((Wp, Np), rel=1e-14)
    assert mean == pytest.approx(mp_, rel=1e-13)
    assert M2 == pytest.approx(Mp, rel=1e-12)
    # combining into an empty group copies the other
    assert s._test_moments_combine(0, 0, 0, 0, Wb, mb, Mb, Nb) == pytest.approx((Wb, mb, Mb, Nb))


def test_anova_numerically_stable_for_large_offsets():
    # Values around 1e9 with small spread: centred summaries keep full precision.
    rng = np.random.default_rng(14)
    groups = [1e9 + rng.normal(0.0, 1.0, size=50), 1e9 + 0.5 + rng.normal(0.0, 1.0, size=50)]
    F, p = stats.f_oneway(*(g - 1e9 for g in groups))
    res = s._test_anova(*summaries(groups))
    assert res["stat"] == pytest.approx(F, rel=1e-6)
