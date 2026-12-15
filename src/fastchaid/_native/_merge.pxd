# Merging the categories of one predictor at one node (design record, sections
# 2, 3c and 9.3): Kass (1980) steps 2-3, Exhaustive CHAID (Biggs, de Ville &
# Suen 1991), SPSS's treatment of small groups and of the missing category of
# ordinal predictors, the Kass / SPSS compatibility switch, and the Bonferroni-
# adjusted p-value of the result.

from ._stats cimport fc_test_result

cdef enum:
    # target types
    FC_T_NOMINAL = 0
    FC_T_ORDINAL = 1
    FC_T_CONTINUOUS = 2
    # growing methods
    FC_CHAID = 0
    FC_EXHAUSTIVE = 1
    # compatibility
    FC_COMPAT_KASS = 0
    FC_COMPAT_SPSS = 1

ctypedef struct fc_target_info:
    int target_type        # FC_T_*
    Py_ssize_t J           # number of classes (categorical targets)
    int chi2_kind          # FC_PEARSON or FC_LIKELIHOOD (nominal target)
    const double *scores   # ordinal target: class scores (J)
    double eps             # convergence of iterative expected frequencies
    int max_iter

ctypedef struct fc_merge_settings:
    int method             # FC_CHAID or FC_EXHAUSTIVE
    int compat             # FC_COMPAT_KASS or FC_COMPAT_SPSS
    double alpha_merge     # Kass step 2 (CHAID only)
    int resplit            # Kass step 3 on / off (CHAID only)
    double alpha_split_merge
    double min_child       # smallest group size (sum of frequency weights)
    int exact_split_limit  # resplitting a nominal compound: exact up to this size

# Category data of one predictor at one node, by code k = 0..K-1.
ctypedef struct fc_category_data:
    Py_ssize_t K
    int predictor_kind     # FC_NOMINAL or FC_ORDINAL (from _distributions)
    int missing_code       # code of the missing category, or -1
    const double *n        # categorical target: K x J counts (frequency-weighted)
    const double *w        # categorical target: K x J case-weighted counts, or NULL
    const double *W        # continuous target: per code sum of w f
    const double *mean     #   weighted mean
    const double *M2       #   sum of w f (y - mean)^2
    const double *N        #   sum of f
    int df_cols            # Kass's pairwise df: classes present in the node

ctypedef struct fc_merge_result:
    int n_groups           # groups after merging (1: predictor cannot split)
    int n_categories       # categories with data (c in the Bonferroni multiplier)
    fc_test_result test    # test of the final r-group table (unadjusted)
    double ss_between      # continuous target: F test's sums of squares (for CSI)
    double ss_within
    double log_bonferroni
    double adj_logp        # min(0, logp + log B)
    int ok                 # 0 on success, < 0 on failure (out of memory)

# Merges one predictor's categories. group_of[k] receives the group (0..r-1,
# numbered in increasing order of their smallest code) of each code with data,
# and -1 for codes without data.
cdef void fc_merge_predictor(const fc_target_info *ti, const fc_merge_settings *ms,
                             const fc_category_data *cd, int *group_of,
                             fc_merge_result *out) noexcept nogil
