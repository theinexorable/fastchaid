"""Build step 1: p-values and counting functions (_distributions.h).

References: mpmath at 50 significant digits (the gold standard, also far in the
tail), scipy where it is finite, and exact integer arithmetic for the counting
functions. Log p-values must agree to about 1e-13 of max(1, |log p|).
"""

import math

import mpmath as mp
import numpy as np
import pytest
from scipy import stats

from fastchaid._native import _stats as s

mp.mp.dps = 50
RTOL = 1e-13


def close(ours, ref, rtol=RTOL):
    return abs(ours - ref) <= rtol * max(1.0, abs(ref))


def ref_chi2_logsf(x, df):
    q = mp.gammainc(mp.mpf(df) / 2, mp.mpf(x) / 2, mp.inf, regularized=True)
    return float(mp.log(q))


def ref_f_logsf(f, d1, d2):
    """log P(F(d1, d2) > f) = log I_x(d2/2, d1/2), x = d2 / (d2 + d1 f).

    mpmath's betainc can fail to converge for a large, non-integer d2; then the
    reference falls back to I_x(a, b) = 1 - I_y(b, a), y = 1 - x, at a precision
    high enough that the subtraction still keeps about 50 digits.
    """
    fm, d1m, d2m = mp.mpf(f), mp.mpf(d1), mp.mpf(d2)
    x = d2m / (d2m + d1m * fm)
    try:
        return float(mp.log(mp.betainc(d2m / 2, d1m / 2, 0, x, regularized=True)))
    except ValueError:
        pass
    digits = 60
    while True:
        with mp.workdps(digits):
            fm, d1m, d2m = mp.mpf(f), mp.mpf(d1), mp.mpf(d2)
            y = d1m * fm / (d2m + d1m * fm)
            value = 1 - mp.betainc(d1m / 2, d2m / 2, 0, y, regularized=True)
            if value > 0 and -mp.log10(value) < digits - 55:
                return float(mp.log(value))
        digits *= 2


# --------------------------------------------------------------------------
# log Gamma, log Beta, log binomial


@pytest.mark.parametrize("x", [1e-300, 1e-10, 0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 9.99, 10.0, 10.01,
                               33.3, 1e3, 2e5, 1e10, 1e100])
def test_lgamma(x):
    ref = float(mp.loggamma(mp.mpf(x)))
    assert abs(s._test_lgamma(x) - ref) <= 5e-15 * max(1.0, abs(ref))


@pytest.mark.parametrize("a", [0.5, 1.5, 3.0, 9.5, 10.0, 50.0, 1e3, 2e5])
@pytest.mark.parametrize("b", [0.5, 1.0, 2.5, 10.0, 100.0, 2e5])
def test_lbeta(a, b):
    ref = float(mp.log(mp.beta(mp.mpf(a), mp.mpf(b))))
    assert abs(s._test_lbeta(a, b) - ref) <= 1e-14 * max(1.0, abs(ref))


@pytest.mark.parametrize("n", [0, 1, 2, 5, 17, 60, 300, 2000])
def test_lchoose_exact(n):
    for k in sorted({0, 1, 2, n // 3, n // 2, n - 1, n} - {-1}):
        if 0 <= k <= n:
            ref = math.log(math.comb(n, k))
            assert abs(s._test_lchoose(n, k) - ref) <= 1e-14 * max(1.0, ref)


def test_lchoose_outside_range_is_minus_infinity():
    assert s._test_lchoose(5, -1) == -math.inf
    assert s._test_lchoose(5, 6) == -math.inf


# --------------------------------------------------------------------------
# chi-square


CHI2_DF = [1, 2, 3, 4, 5, 7, 10, 30, 100, 300, 1000, 5000]
CHI2_Q = [1e-8, 1e-3, 0.1, 0.5, 0.9, 1.0, 1.1, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0, 1e3]


@pytest.mark.parametrize("df", CHI2_DF)
def test_chi2_logsf_against_mpmath(df):
    for q in CHI2_Q:
        x = q * df
        ours, ref = s._test_chi2_logsf(x, df), ref_chi2_logsf(x, df)
        assert close(ours, ref), (x, df, ours, ref)


def test_chi2_logsf_against_scipy():
    for df in CHI2_DF:
        for q in [0.01, 0.5, 1.0, 2.0, 5.0]:
            x = q * df
            ref = stats.chi2.logsf(x, df)
            assert close(s._test_chi2_logsf(x, df), ref, 1e-12), (x, df)


def test_chi2_far_tail_where_scipy_underflows():
    # scipy's logsf returns -inf here; the log-space computation stays exact.
    for x, df in [(2000.0, 1), (5000.0, 3), (1e5, 10), (1e6, 100)]:
        assert stats.chi2.logsf(x, df) == -math.inf
        ours, ref = s._test_chi2_logsf(x, df), ref_chi2_logsf(x, df)
        assert math.isfinite(ours) and close(ours, ref), (x, df, ours, ref)


def test_chi2_edge_cases():
    assert s._test_chi2_logsf(0.0, 3) == 0.0
    assert s._test_chi2_logsf(-1.0, 3) == 0.0
    assert s._test_chi2_logsf(math.inf, 3) == -math.inf
    assert math.isnan(s._test_chi2_logsf(1.0, 0))
    assert math.isnan(s._test_chi2_logsf(1.0, -2))
    assert math.isnan(s._test_chi2_logsf(math.nan, 2))


# --------------------------------------------------------------------------
# F


F_D1 = [1, 2, 3, 4, 5, 9, 10, 50, 200]
F_D2 = [1, 2, 5, 10, 47, 100, 1000, 1e4, 1e5, 4e5]
F_F = [1e-6, 0.01, 0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0, 1e3, 1e5]


@pytest.mark.parametrize("d1", F_D1)
def test_f_logsf_against_mpmath(d1):
    for d2 in F_D2:
        for f in F_F:
            ours, ref = s._test_f_logsf(f, d1, d2), ref_f_logsf(f, d1, d2)
            assert close(ours, ref), (f, d1, d2, ours, ref)


@pytest.mark.parametrize("d1", [1, 2, 3, 4])
def test_f_logsf_non_integer_d2(d1):
    # With case weights the within-groups degrees of freedom need not be whole.
    for d2 in [7.25, 123456.75]:
        for f in [0.01, 0.5, 1.0, 2.0, 5.0, 30.0, 1e3]:
            ours, ref = s._test_f_logsf(f, d1, d2), ref_f_logsf(f, d1, d2)
            assert close(ours, ref), (f, d1, d2, ours, ref)


def test_f_logsf_against_scipy():
    for d1 in [1, 3, 10]:
        for d2 in [5, 100, 1e5]:
            for f in [0.5, 1.0, 2.0, 5.0]:
                ours, ref = s._test_f_logsf(f, d1, d2), stats.f.logsf(f, d1, d2)
                if not close(ours, ref, 1e-12):
                    # older scipy (e.g. 1.13) is off by ~1e-10 for very large d2;
                    # then the 50-digit reference decides
                    assert close(ours, ref, 1e-9) and close(ours, ref_f_logsf(f, d1, d2)), \
                        (f, d1, d2)


def test_f_far_tail():
    for f, d1, d2 in [(1e6, 3, 4e5), (1e4, 10, 1e5), (1e8, 2, 50)]:
        ours, ref = s._test_f_logsf(f, d1, d2), ref_f_logsf(f, d1, d2)
        assert math.isfinite(ours) and close(ours, ref), (f, d1, d2, ours, ref)


def test_f_edge_cases():
    assert s._test_f_logsf(0.0, 2, 10) == 0.0
    assert s._test_f_logsf(math.inf, 2, 10) == -math.inf
    assert math.isnan(s._test_f_logsf(1.0, 0, 10))
    assert math.isnan(s._test_f_logsf(1.0, 2, 0))


# --------------------------------------------------------------------------
# Stirling numbers and Bonferroni multipliers (exact integers)


def stirling2_table(nmax):
    S = [[0] * (nmax + 1) for _ in range(nmax + 1)]
    S[0][0] = 1
    for n in range(1, nmax + 1):
        for k in range(1, n + 1):
            S[n][k] = k * S[n - 1][k] + S[n - 1][k - 1]
    return S


S_EXACT = stirling2_table(80)


def log_int(v):
    return -math.inf if v == 0 else math.log(v)


def test_stirling2_small_table():
    for n in range(0, 81):
        for k in range(0, n + 2):
            exact = S_EXACT[n][k] if k <= n else 0
            ours = s._test_log_stirling2(n, k)
            if exact == 0:
                assert ours == -math.inf, (n, k)
            else:
                assert abs(ours - log_int(exact)) <= 1e-13 * max(1.0, math.log(exact)), (n, k)


@pytest.mark.parametrize("n,k", [(200, 2), (200, 5), (200, 30), (500, 7), (1000, 12), (300, 299)])
def test_stirling2_large(n, k):
    exact = sum((-1) ** i * math.comb(k, i) * (k - i) ** n for i in range(k + 1)) // math.factorial(k)
    assert abs(s._test_log_stirling2(n, k) - math.log(exact)) <= 1e-13 * math.log(exact)


def comb0(n, k):
    return math.comb(n, k) if 0 <= k <= n else 0


def bonferroni_exact(kind, c, r):
    if kind == "nominal":
        return S_EXACT[c][r]
    if kind == "ordinal":
        return comb0(c - 1, r - 1)
    return comb0(c - 2, r - 2) + r * comb0(c - 2, r - 1)  # floating


@pytest.mark.parametrize("kind", ["nominal", "ordinal", "floating"])
def test_bonferroni_multipliers(kind):
    for c in range(2 if kind == "floating" else 1, 41):
        for r in range(1, c + 1):
            exact = bonferroni_exact(kind, c, r)
            ours = s._test_log_bonferroni(kind, c, r)
            assert abs(ours - math.log(exact)) <= 1e-13 * max(1.0, math.log(exact)), (kind, c, r)


def test_bonferroni_no_merging_is_one():
    # Keeping all c categories means one way: multiplier 1, log 0.
    for kind in ["nominal", "ordinal", "floating"]:
        assert s._test_log_bonferroni(kind, 7, 7) == pytest.approx(0.0, abs=1e-14)


def test_bonferroni_kass_worked_values():
    # Kass (1980): a free predictor with 4 categories merged into 2 groups can be
    # split 7 ways; a monotonic one 3 ways.
    assert math.exp(s._test_log_bonferroni("nominal", 4, 2)) == pytest.approx(7.0)
    assert math.exp(s._test_log_bonferroni("ordinal", 4, 2)) == pytest.approx(3.0)


def test_bonferroni_invalid():
    assert math.isnan(s._test_log_bonferroni("nominal", 3, 4))
    assert math.isnan(s._test_log_bonferroni("nominal", 3, 0))
    assert math.isnan(s._test_log_bonferroni("other", 3, 2))


def test_no_numpy_needed_for_scalars():
    # The functions take and return plain Python floats.
    assert isinstance(s._test_chi2_logsf(np.float64(3.84), 1), float)


def test_same_results_from_many_threads():
    # The functions keep no shared state, so threads (also on free-threaded
    # Python) get exactly the sequential results.
    from concurrent.futures import ThreadPoolExecutor

    args = [(f, d1, d2) for f in (0.5, 2.0, 30.0) for d1 in (1, 3, 10) for d2 in (50, 1e5)] * 20
    sequential = [s._test_f_logsf(*a) for a in args]
    with ThreadPoolExecutor(8) as pool:
        threaded = list(pool.map(lambda a: s._test_f_logsf(*a), args))
    assert threaded == sequential
