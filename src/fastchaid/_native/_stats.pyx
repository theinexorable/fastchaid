# Statistical tests (design record, section 9.3; build plan step 2).
#
# Build plan step 1: only the test functions for _distributions.h. Functions
# whose names start with _test_ are used by the test suite only, never by the
# library (build plan, agreed decision 1).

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
