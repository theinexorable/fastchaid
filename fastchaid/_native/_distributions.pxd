# Cython declarations for _distributions.h (plain C; see that file).

cdef extern from "_distributions.h" nogil:
    enum: FC_NOMINAL
    enum: FC_ORDINAL
    enum: FC_FLOATING

    double fc_lgamma(double x)
    double fc_lbeta(double a, double b)
    double fc_lchoose(double n, double k)
    double fc_chi2_logsf(double x, double df)
    double fc_f_logsf(double f, double d1, double d2)
    double fc_log_stirling2(int n, int k)
    double fc_log_bonferroni(int kind, int c, int r)
