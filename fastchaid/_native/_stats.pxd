# Statistical tests of CHAID (design record, section 9.3; SPSS Modeler
# Algorithms Guide, "CHAID Algorithms", "Statistical Tests Used").
#
# Tables are row-major C arrays of doubles: I rows (categories of the
# predictor) by J columns (categories of the target).
#   n : frequency-weighted counts, n_ij = sum of f over the cell's records
#   w : case- and frequency-weighted counts, w_ij = sum of w * f, or NULL when
#       there are no case weights
# Every function is pure; scratch memory comes from the caller (`work`), so the
# functions allocate nothing and can run in any thread.

cdef enum:
    FC_PEARSON = 0
    FC_LIKELIHOOD = 1

ctypedef struct fc_test_result:
    double stat        # X2, G2, H2 or F
    double df          # chi-square df; for F: df1
    double df2         # F only: df2 (0 otherwise)
    double logp        # log of the unadjusted p-value
    int iterations     # iterative fits: iterations used, negative if not converged

ctypedef struct fc_anova_result:
    double stat        # F
    double df1
    double df2
    double ss_between
    double ss_within
    double logp

# Scratch sizes (in doubles) for the functions below.
cdef Py_ssize_t fc_work_chi2(Py_ssize_t I, Py_ssize_t J) noexcept nogil
cdef Py_ssize_t fc_work_row_effects(Py_ssize_t I, Py_ssize_t J) noexcept nogil

# Expected frequencies under independence: n_i. n_.j / n.. without case
# weights; with case weights, m_ij = alpha_i beta_j / wbar_ij from the guide's
# iterative procedure. Returns the iterations used (0 for the closed form),
# negative if max_iter was reached.
cdef int fc_expected_independence(const double *n, const double *w,
                                  Py_ssize_t I, Py_ssize_t J, double *m,
                                  double *work, double eps, int max_iter) noexcept nogil

# Expected frequencies under Goodman's row-effects model (ordinal target),
# m_ij = alpha_i beta_j gamma_i^(s_j - sbar) / wbar_ij.
cdef int fc_expected_row_effects(const double *n, const double *w,
                                 const double *scores, Py_ssize_t I, Py_ssize_t J,
                                 double *m, double *work, double eps,
                                 int max_iter) noexcept nogil

# Pearson X2 or likelihood-ratio G2 test of independence. df = (I' - 1)(d - 1),
# I' = rows with data, d = df_cols if > 0, else columns with data.
cdef void fc_chi2_test(const double *n, const double *w, Py_ssize_t I, Py_ssize_t J,
                       int kind, int df_cols, double eps, int max_iter,
                       double *m, double *work, fc_test_result *out) noexcept nogil

# Ordinal target: H2 = 2 sum m_row ln(m_row / m_ind), df = I' - 1.
cdef void fc_row_effects_test(const double *n, const double *w, const double *scores,
                              Py_ssize_t I, Py_ssize_t J, double eps, int max_iter,
                              double *m_row, double *m_ind, double *work,
                              fc_test_result *out) noexcept nogil

# One-way ANOVA F test from per-category summaries: W = sum of w f, mean =
# weighted mean, M2 = sum of w f (y - mean)^2, N = sum of f.
cdef void fc_anova(const double *W, const double *mean, const double *M2,
                   const double *N, Py_ssize_t I, fc_anova_result *out) noexcept nogil

# Adds the summaries of a second group into (W, mean, M2, N) (Chan et al. 1979).
cdef void fc_moments_combine(double *W, double *mean, double *M2, double *N,
                             double W2, double mean2, double M2_2,
                             double N2) noexcept nogil
