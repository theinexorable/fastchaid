# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
#
# Statistical tests of CHAID (declarations and conventions: _stats.pxd).
# Source: IBM SPSS Modeler Algorithms Guide, "CHAID Algorithms", section
# "Statistical Tests Used" (scale target: F test; nominal target: Pearson and
# likelihood-ratio chi-square, expected frequencies with and without case
# weights; ordinal target: Goodman's row-effects model).
#
# Two points the guide leaves open, decided here (design record, section 2):
# - Row-effects step 2 prints n_.j in the numerator of alpha_i; its own right-
#   hand side (alpha_i n_i. / sum_j m_ij) shows n_i. is meant, which is used.
# - A cell without records has no average case weight wbar_ij = w_ij / n_ij;
#   the table's overall average w../n.. is used, so that equal case weights
#   give exactly the expected frequencies of the unweighted formula.
#
# Functions whose names start with _test_ are used by the test suite only
# (build plan, agreed decision 1).

from libc.math cimport exp, fabs, isfinite, log, INFINITY
from libc.stdlib cimport free, malloc

from ._distributions cimport (
    FC_FLOATING,
    FC_NOMINAL,
    FC_ORDINAL,
    fc_chi2_logsf,
    fc_f_logsf,
    fc_lbeta,
    fc_lchoose,
    fc_lgamma,
    fc_log_bonferroni,
    fc_log_stirling2,
)


# ---------------------------------------------------------------------------
# Scratch sizes

cdef Py_ssize_t fc_work_chi2(Py_ssize_t I, Py_ssize_t J) noexcept nogil:
    return 2 * I + 2 * J + 2 * I * J


cdef Py_ssize_t fc_work_row_effects(Py_ssize_t I, Py_ssize_t J) noexcept nogil:
    return 3 * I + 3 * J + 3 * I * J


# ---------------------------------------------------------------------------
# Helpers

cdef double _margins(const double *n, Py_ssize_t I, Py_ssize_t J,
                     double *r, double *c) noexcept nogil:
    """Row totals r, column totals c; returns the grand total."""
    cdef Py_ssize_t i, j
    cdef double tot = 0.0
    for j in range(J):
        c[j] = 0.0
    for i in range(I):
        r[i] = 0.0
        for j in range(J):
            r[i] += n[i * J + j]
            c[j] += n[i * J + j]
        tot += r[i]
    return tot


cdef void _inverse_wbar(const double *n, const double *w, Py_ssize_t size,
                        double tot, double *iw) noexcept nogil:
    """iw_ij = 1 / wbar_ij = n_ij / w_ij; empty cells: the overall n.. / w.."""
    cdef Py_ssize_t k
    cdef double wtot = 0.0, idef
    if w == NULL:
        for k in range(size):
            iw[k] = 1.0
        return
    for k in range(size):
        wtot += w[k]
    idef = tot / wtot if wtot > 0.0 else 1.0
    for k in range(size):
        iw[k] = n[k] / w[k] if (n[k] > 0.0 and w[k] > 0.0) else idef


cdef inline double _gpow(double gamma, double d) noexcept nogil:
    """gamma^d for gamma > 0."""
    return 1.0 if d == 0.0 else exp(d * log(gamma))


cdef Py_ssize_t _count_positive(const double *v, Py_ssize_t size) noexcept nogil:
    cdef Py_ssize_t k, cnt = 0
    for k in range(size):
        if v[k] > 0.0:
            cnt += 1
    return cnt


# ---------------------------------------------------------------------------
# Expected frequencies

cdef int fc_expected_independence(const double *n, const double *w,
                                  Py_ssize_t I, Py_ssize_t J, double *m,
                                  double *work, double eps, int max_iter) noexcept nogil:
    cdef double *r = work
    cdef double *c = work + I
    cdef double *alpha = work + I + J
    cdef double *beta = work + 2 * I + J
    cdef double *iw = work + 2 * I + 2 * J
    cdef double *prev = iw + I * J
    cdef Py_ssize_t i, j, k, size = I * J
    cdef double tot, s, v, diff, maxdiff
    cdef int it

    tot = _margins(n, I, J, r, c)
    if tot <= 0.0:
        for k in range(size):
            m[k] = 0.0
        return 0
    if w == NULL:
        for i in range(I):
            for j in range(J):
                m[i * J + j] = r[i] * c[j] / tot
        return 0

    # Guide, steps 1-5: alpha_i and beta_j alternately fitted to the row and
    # column totals of n, with m_ij = alpha_i beta_j / wbar_ij.
    _inverse_wbar(n, w, size, tot, iw)
    for i in range(I):
        alpha[i] = 1.0
    for j in range(J):
        beta[j] = 1.0
    for k in range(size):
        m[k] = iw[k]
    for it in range(1, max_iter + 1):
        for k in range(size):
            prev[k] = m[k]
        for i in range(I):
            s = 0.0
            for j in range(J):
                s += iw[i * J + j] * beta[j]
            alpha[i] = r[i] / s if (r[i] > 0.0 and s > 0.0) else 0.0
        for j in range(J):
            s = 0.0
            for i in range(I):
                s += iw[i * J + j] * alpha[i]
            beta[j] = c[j] / s if (c[j] > 0.0 and s > 0.0) else 0.0
        maxdiff = 0.0
        for i in range(I):
            for j in range(J):
                v = iw[i * J + j] * alpha[i] * beta[j]
                diff = fabs(v - prev[i * J + j])
                if diff > maxdiff:
                    maxdiff = diff
                m[i * J + j] = v
        if maxdiff < eps:
            return it
    return -max_iter


cdef int fc_expected_row_effects(const double *n, const double *w,
                                 const double *scores, Py_ssize_t I, Py_ssize_t J,
                                 double *m, double *work, double eps,
                                 int max_iter) noexcept nogil:
    cdef double *r = work
    cdef double *c = work + I
    cdef double *alpha = work + I + J
    cdef double *beta = work + 2 * I + J
    cdef double *gamma = work + 2 * I + 2 * J
    cdef double *d = work + 3 * I + 2 * J
    cdef double *iw = work + 3 * I + 3 * J
    cdef double *prev = iw + I * J
    cdef double *mstar = prev + I * J
    cdef Py_ssize_t i, j, k, size = I * J
    cdef double tot, s, v, diff, maxdiff, wcol, wsum, sbar, num, den, g
    cdef int it

    tot = _margins(n, I, J, r, c)
    if tot <= 0.0:
        for k in range(size):
            m[k] = 0.0
        return 0

    # Centre the scores at sbar = sum_j w_.j s_j / sum_j w_.j.
    wsum = 0.0
    sbar = 0.0
    for j in range(J):
        wcol = 0.0
        for i in range(I):
            wcol += w[i * J + j] if w != NULL else n[i * J + j]
        wsum += wcol
        sbar += wcol * scores[j]
    sbar = sbar / wsum if wsum > 0.0 else 0.0
    for j in range(J):
        d[j] = scores[j] - sbar

    # Guide, steps 1-7.
    _inverse_wbar(n, w, size, tot, iw)
    for i in range(I):
        alpha[i] = 1.0
        gamma[i] = 1.0
    for j in range(J):
        beta[j] = 1.0
    for k in range(size):
        m[k] = iw[k]
    for it in range(1, max_iter + 1):
        for k in range(size):
            prev[k] = m[k]
        for i in range(I):                                   # step 2
            s = 0.0
            for j in range(J):
                s += iw[i * J + j] * beta[j] * _gpow(gamma[i], d[j])
            alpha[i] = r[i] / s if (r[i] > 0.0 and s > 0.0) else 0.0
        for j in range(J):                                   # step 3
            s = 0.0
            for i in range(I):
                s += iw[i * J + j] * alpha[i] * _gpow(gamma[i], d[j])
            beta[j] = c[j] / s if (c[j] > 0.0 and s > 0.0) else 0.0
        for i in range(I):                                   # steps 4-5
            num = 0.0
            den = 0.0
            for j in range(J):
                v = iw[i * J + j] * alpha[i] * beta[j] * _gpow(gamma[i], d[j])
                mstar[i * J + j] = v
                num += d[j] * (n[i * J + j] - v)
                den += d[j] * d[j] * v
            g = 1.0 + num / den if den > 0.0 else 1.0
            if g > 0.0:
                gamma[i] *= g
        maxdiff = 0.0                                        # steps 6-7
        for i in range(I):
            for j in range(J):
                v = iw[i * J + j] * alpha[i] * beta[j] * _gpow(gamma[i], d[j])
                if not isfinite(v):
                    return -it
                diff = fabs(v - prev[i * J + j])
                if diff > maxdiff:
                    maxdiff = diff
                m[i * J + j] = v
        if maxdiff < eps:
            return it
    return -max_iter


# ---------------------------------------------------------------------------
# Tests

cdef void fc_chi2_test(const double *n, const double *w, Py_ssize_t I, Py_ssize_t J,
                       int kind, int df_cols, double eps, int max_iter,
                       double *m, double *work, fc_test_result *out) noexcept nogil:
    cdef Py_ssize_t k, rows, cols, size = I * J
    cdef double stat = 0.0, nk, mk, diff
    out.iterations = fc_expected_independence(n, w, I, J, m, work, eps, max_iter)
    # work now starts with the row totals (I) and column totals (J)
    rows = _count_positive(work, I)
    cols = _count_positive(work + I, J) if df_cols <= 0 else df_cols
    for k in range(size):
        nk = n[k]
        mk = m[k]
        if mk <= 0.0:
            continue
        if kind == FC_PEARSON:
            diff = nk - mk
            stat += diff * diff / mk
        elif nk > 0.0:
            stat += 2.0 * nk * log(nk / mk)
    if stat < 0.0:      # G2 can round to a tiny negative value
        stat = 0.0
    out.stat = stat
    out.df = <double>((rows - 1) * (cols - 1)) if (rows > 1 and cols > 1) else 0.0
    out.df2 = 0.0
    out.logp = fc_chi2_logsf(stat, out.df) if out.df > 0.0 else 0.0


cdef void fc_row_effects_test(const double *n, const double *w, const double *scores,
                              Py_ssize_t I, Py_ssize_t J, double eps, int max_iter,
                              double *m_row, double *m_ind, double *work,
                              fc_test_result *out) noexcept nogil:
    cdef Py_ssize_t k, rows, cols, size = I * J
    cdef double stat = 0.0
    cdef int it_ind
    it_ind = fc_expected_independence(n, w, I, J, m_ind, work, eps, max_iter)
    rows = _count_positive(work, I)
    cols = _count_positive(work + I, J)
    out.iterations = fc_expected_row_effects(n, w, scores, I, J, m_row, work, eps, max_iter)
    if it_ind < 0 and out.iterations >= 0:
        out.iterations = it_ind
    for k in range(size):
        if m_row[k] > 0.0 and m_ind[k] > 0.0:
            stat += 2.0 * m_row[k] * log(m_row[k] / m_ind[k])
    if stat < 0.0:
        stat = 0.0
    out.stat = stat
    out.df = <double>(rows - 1) if (rows > 1 and cols > 1) else 0.0
    out.df2 = 0.0
    out.logp = fc_chi2_logsf(stat, out.df) if out.df > 0.0 else 0.0


cdef void fc_anova(const double *W, const double *mean, const double *M2,
                   const double *N, Py_ssize_t I, fc_anova_result *out) noexcept nogil:
    cdef Py_ssize_t i, groups = 0
    cdef double wt = 0.0, nt = 0.0, grand = 0.0, ssb = 0.0, ssw = 0.0, dev
    for i in range(I):
        if W[i] > 0.0:
            groups += 1
            wt += W[i]
            nt += N[i]
            grand += W[i] * mean[i]
            ssw += M2[i]
    out.df1 = <double>(groups - 1)
    out.df2 = nt - groups
    out.ss_within = ssw
    out.ss_between = 0.0
    out.stat = 0.0
    out.logp = 0.0
    if groups < 2:
        out.df1 = 0.0
        return
    grand /= wt
    for i in range(I):
        if W[i] > 0.0:
            dev = mean[i] - grand
            ssb += W[i] * dev * dev
    out.ss_between = ssb
    if out.df2 <= 0.0:
        return                      # no within-group information: not testable
    if ssw <= 0.0:
        if ssb > 0.0:               # groups differ and are each constant
            out.stat = INFINITY
            out.logp = -INFINITY
        return
    out.stat = (ssb / out.df1) / (ssw / out.df2)
    out.logp = fc_f_logsf(out.stat, out.df1, out.df2)


cdef void fc_moments_combine(double *W, double *mean, double *M2, double *N,
                             double W2, double mean2, double M2_2,
                             double N2) noexcept nogil:
    cdef double wn = W[0] + W2, delta
    N[0] += N2
    if W2 <= 0.0:
        return
    if W[0] <= 0.0:
        W[0] = W2
        mean[0] = mean2
        M2[0] = M2_2
        return
    delta = mean2 - mean[0]
    mean[0] += delta * W2 / wn
    M2[0] += M2_2 + delta * delta * W[0] * W2 / wn
    W[0] = wn


# ---------------------------------------------------------------------------
# Test functions (tests only)

_KINDS = {"nominal": FC_NOMINAL, "ordinal": FC_ORDINAL, "floating": FC_FLOATING}


def _test_lgamma(double x):
    return fc_lgamma(x)


def _test_lbeta(double a, double b):
    return fc_lbeta(a, b)


def _test_lchoose(double n, double k):
    return fc_lchoose(n, k)


def _test_chi2_logsf(double x, double df):
    return fc_chi2_logsf(x, df)


def _test_f_logsf(double f, double d1, double d2):
    return fc_f_logsf(f, d1, d2)


def _test_log_stirling2(int n, int k):
    return fc_log_stirling2(n, k)


def _test_log_bonferroni(str kind, int c, int r):
    return fc_log_bonferroni(_KINDS.get(kind, -1), c, r)


cdef double *_alloc(Py_ssize_t size) except NULL:
    cdef double *p = <double *>malloc((size if size > 0 else 1) * sizeof(double))
    if p == NULL:
        raise MemoryError()
    return p


cdef list _rows(const double *m, Py_ssize_t I, Py_ssize_t J):
    cdef Py_ssize_t i, j
    return [[m[i * J + j] for j in range(J)] for i in range(I)]


def _test_chi2(const double[:, ::1] n, w=None, str kind="pearson", int df_cols=0,
               double eps=1e-3, int max_iter=100):
    """Chi-square test of independence on a table (rows: predictor categories)."""
    cdef Py_ssize_t I = n.shape[0], J = n.shape[1]
    cdef const double[:, ::1] wv
    cdef const double *wp = NULL
    cdef fc_test_result res
    cdef double *m = _alloc(I * J)
    cdef double *work = _alloc(fc_work_chi2(I, J))
    if w is not None:
        wv = w
        wp = &wv[0, 0]
    try:
        fc_chi2_test(&n[0, 0], wp, I, J, FC_PEARSON if kind == "pearson" else FC_LIKELIHOOD,
                     df_cols, eps, max_iter, m, work, &res)
        return {"stat": res.stat, "df": res.df, "logp": res.logp,
                "iterations": res.iterations, "expected": _rows(m, I, J)}
    finally:
        free(m)
        free(work)


def _test_row_effects(const double[:, ::1] n, scores, w=None, double eps=1e-3,
                      int max_iter=100):
    """Row-effects test (ordinal target) on a table."""
    cdef Py_ssize_t I = n.shape[0], J = n.shape[1], j
    cdef const double[:, ::1] wv
    cdef const double *wp = NULL
    cdef fc_test_result res
    cdef double *m_row = _alloc(I * J)
    cdef double *m_ind = _alloc(I * J)
    cdef double *s = _alloc(J)
    cdef double *work = _alloc(fc_work_row_effects(I, J))
    if w is not None:
        wv = w
        wp = &wv[0, 0]
    try:
        for j in range(J):
            s[j] = scores[j]
        fc_row_effects_test(&n[0, 0], wp, s, I, J, eps, max_iter, m_row, m_ind, work, &res)
        return {"stat": res.stat, "df": res.df, "logp": res.logp,
                "iterations": res.iterations,
                "expected_row": _rows(m_row, I, J), "expected_ind": _rows(m_ind, I, J)}
    finally:
        free(m_row)
        free(m_ind)
        free(s)
        free(work)


def _test_anova(const double[::1] W, const double[::1] mean, const double[::1] M2,
                const double[::1] N):
    """F test from per-category summaries."""
    cdef fc_anova_result res
    fc_anova(&W[0], &mean[0], &M2[0], &N[0], W.shape[0], &res)
    return {"stat": res.stat, "df1": res.df1, "df2": res.df2, "logp": res.logp,
            "ss_between": res.ss_between, "ss_within": res.ss_within}


def _test_moments_combine(double W1, double mean1, double M2_1, double N1,
                          double W2, double mean2, double M2_2, double N2):
    fc_moments_combine(&W1, &mean1, &M2_1, &N1, W2, mean2, M2_2, N2)
    return W1, mean1, M2_1, N1
