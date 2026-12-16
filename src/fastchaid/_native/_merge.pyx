# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
#
# Merging the categories of one predictor at one node (see _merge.pxd).
#
# Sources: Kass (1980), steps 2-3 and the Bonferroni multipliers; IBM SPSS
# Modeler Algorithms Guide, "CHAID Algorithms": merging steps 1-6, Exhaustive
# CHAID, blank handling. Choices where the sources are silent or differ are
# recorded in the design record (sections 2 and 3c):
# - merging stops at two groups (SPSS step 1);
# - Kass step 3 (re-splitting) checks every compound group of 3 or more
#   categories under compat="kass" (Kass's wording) and only the newly formed
#   one under compat="spss" (SPSS step 4); a nominal compound of more than
#   exact_split_limit categories is split only between categories ordered by
#   their target profile;
# - the missing category of an ordinal predictor may join any group during
#   merging under "kass"; under "spss" it is set aside, then either joined to
#   its most similar group or kept separate, whichever gives the smaller
#   adjusted p-value;
# - pairwise chi-square tests use d - 1 df with d = target classes present in
#   the node under "kass", and only the classes present in the two groups
#   under "spss";
# - groups smaller than min_child are merged with their most similar eligible
#   group (SPSS step 6), smallest group first;
# - Exhaustive CHAID: the Bonferroni multiplier is the number of pairs tried
#   over the merge steps, as IBM SPSS computes it (measured for c = 2..12 in
#   SPSS 27 and 32 by the openCHAID R package, 0.2.0): nominal c(c^2-1)/6,
#   ordinal and floating c(c-1)/2, and 1 when no categories are merged. (The
#   Algorithms Guide prints c(c^2-1)/2 for nominal, three times larger.)
# Ties are broken by the lowest group position, so results are deterministic.

from libc.math cimport log, INFINITY
from libc.stdlib cimport calloc, free, malloc
from libc.string cimport memcpy, memset

from ._distributions cimport FC_FLOATING, FC_NOMINAL, FC_ORDINAL, fc_log_bonferroni
from ._stats cimport (
    FC_LIKELIHOOD,
    FC_PEARSON,
    fc_anova,
    fc_anova_result,
    fc_chi2_test,
    fc_moments_combine,
    fc_row_effects_test,
    fc_work_chi2,
    fc_work_row_effects,
)


ctypedef struct Ctx:
    const fc_target_info *ti
    const fc_merge_settings *ms
    const fc_category_data *cd
    Py_ssize_t K
    Py_ssize_t J
    bint cat                 # categorical target
    bint ordinal             # ordinal predictor
    int missing              # missing code with data, or -1
    bint float_free          # the missing group may pair with any group
    int df_cols              # df columns for pairwise tests (0 = from the pair)
    # group slots (slot k starts as category k)
    double *gn
    double *gw
    double *gW
    double *gmean
    double *gM2
    double *gN
    double *gsize
    int *alive
    int *gmin                # smallest non-missing code in the slot, K if none
    int *group_of            # slot of each code, -1 if no data or set aside
    double *pair_logp        # cache, K x K
    char *pair_valid
    # scratch for tests
    double *tab_n
    double *tab_w
    double *tW
    double *tmean
    double *tM2
    double *tN
    double *m
    double *m2
    double *work
    int *order
    int *codes
    int *snapshot


# ---------------------------------------------------------------------------
# Building and testing tables of groups

cdef void _add_code_to_slot(Ctx *c, int g, int k) noexcept nogil:
    cdef Py_ssize_t j
    cdef const fc_category_data *cd = c.cd
    if c.cat:
        for j in range(c.J):
            c.gn[g * c.J + j] += cd.n[k * c.J + j]
            c.gsize[g] += cd.n[k * c.J + j]
            if cd.w != NULL:
                c.gw[g * c.J + j] += cd.w[k * c.J + j]
    else:
        fc_moments_combine(&c.gW[g], &c.gmean[g], &c.gM2[g], &c.gN[g],
                           cd.W[k], cd.mean[k], cd.M2[k], cd.N[k])
        c.gsize[g] = c.gN[g]


cdef void _clear_slot(Ctx *c, int g) noexcept nogil:
    cdef Py_ssize_t j
    if c.cat:
        for j in range(c.J):
            c.gn[g * c.J + j] = 0.0
            if c.gw != NULL:
                c.gw[g * c.J + j] = 0.0
    else:
        c.gW[g] = 0.0
        c.gmean[g] = 0.0
        c.gM2[g] = 0.0
        c.gN[g] = 0.0
    c.gsize[g] = 0.0


cdef void _rebuild_slot(Ctx *c, int g) noexcept nogil:
    """Recomputes a slot's statistics and gmin from its member codes."""
    cdef Py_ssize_t k
    _clear_slot(c, g)
    c.gmin[g] = <int>c.K
    for k in range(c.K):
        if c.group_of[k] == g:
            _add_code_to_slot(c, g, <int>k)
            if k != c.missing and k < c.gmin[g]:
                c.gmin[g] = <int>k
    _invalidate(c, g)


cdef void _invalidate(Ctx *c, int g) noexcept nogil:
    cdef Py_ssize_t h
    for h in range(c.K):
        c.pair_valid[g * c.K + h] = 0
        c.pair_valid[h * c.K + g] = 0


cdef void _test_rows(Ctx *c, Py_ssize_t r, int df_cols, fc_test_result *res,
                     double *ssb, double *ssw) noexcept nogil:
    """Tests the r rows already placed in the scratch tables."""
    cdef fc_anova_result a
    cdef const fc_target_info *ti = c.ti
    ssb[0] = 0.0
    ssw[0] = 0.0
    if c.cat:
        if ti.target_type == FC_T_ORDINAL:
            fc_row_effects_test(c.tab_n, c.tab_w if c.cd.w != NULL else NULL, ti.scores,
                                r, c.J, ti.eps, ti.max_iter, c.m, c.m2, c.work, res)
        else:
            fc_chi2_test(c.tab_n, c.tab_w if c.cd.w != NULL else NULL, r, c.J,
                         ti.chi2_kind, df_cols, ti.eps, ti.max_iter, c.m, c.work, res)
    else:
        fc_anova(c.tW, c.tmean, c.tM2, c.tN, r, &a)
        res.stat = a.stat
        res.df = a.df1
        res.df2 = a.df2
        res.logp = a.logp
        res.iterations = 0
        ssb[0] = a.ss_between
        ssw[0] = a.ss_within


cdef void _place_slot(Ctx *c, Py_ssize_t row, int g) noexcept nogil:
    if c.cat:
        memcpy(c.tab_n + row * c.J, c.gn + g * c.J, c.J * sizeof(double))
        if c.cd.w != NULL:
            memcpy(c.tab_w + row * c.J, c.gw + g * c.J, c.J * sizeof(double))
    else:
        c.tW[row] = c.gW[g]
        c.tmean[row] = c.gmean[g]
        c.tM2[row] = c.gM2[g]
        c.tN[row] = c.gN[g]


cdef void _clear_row(Ctx *c, Py_ssize_t row) noexcept nogil:
    cdef Py_ssize_t j
    if c.cat:
        for j in range(c.J):
            c.tab_n[row * c.J + j] = 0.0
            if c.cd.w != NULL:
                c.tab_w[row * c.J + j] = 0.0
    else:
        c.tW[row] = 0.0
        c.tmean[row] = 0.0
        c.tM2[row] = 0.0
        c.tN[row] = 0.0


cdef void _add_code_to_row(Ctx *c, Py_ssize_t row, int k) noexcept nogil:
    cdef Py_ssize_t j
    cdef const fc_category_data *cd = c.cd
    if c.cat:
        for j in range(c.J):
            c.tab_n[row * c.J + j] += cd.n[k * c.J + j]
            if cd.w != NULL:
                c.tab_w[row * c.J + j] += cd.w[k * c.J + j]
    else:
        fc_moments_combine(&c.tW[row], &c.tmean[row], &c.tM2[row], &c.tN[row],
                           cd.W[k], cd.mean[k], cd.M2[k], cd.N[k])


cdef double _pair_logp(Ctx *c, int a, int b) noexcept nogil:
    cdef fc_test_result res
    cdef double ssb, ssw
    cdef Py_ssize_t key = a * c.K + b
    if c.pair_valid[key]:
        return c.pair_logp[key]
    _place_slot(c, 0, a)
    _place_slot(c, 1, b)
    _test_rows(c, 2, c.df_cols, &res, &ssb, &ssw)
    c.pair_logp[key] = res.logp
    c.pair_logp[b * c.K + a] = res.logp
    c.pair_valid[key] = 1
    c.pair_valid[b * c.K + a] = 1
    return res.logp


# ---------------------------------------------------------------------------
# Group order and eligibility

cdef int _order(Ctx *c) noexcept nogil:
    """Alive slots sorted by gmin (a missing-only group last); returns count."""
    cdef int g, i, j, v, cnt = 0
    for g in range(c.K):
        if c.alive[g]:
            v = g
            i = cnt - 1
            while i >= 0 and (c.gmin[c.order[i]] > c.gmin[v] or
                              (c.gmin[c.order[i]] == c.gmin[v] and c.order[i] > v)):
                c.order[i + 1] = c.order[i]
                i -= 1
            c.order[i + 1] = v
            cnt += 1
    return cnt


cdef bint _is_float_only(Ctx *c, int g) noexcept nogil:
    return c.gmin[g] == c.K


cdef int _best_pair(Ctx *c, int G, int *pa, int *pb, double *plogp) noexcept nogil:
    """Most similar eligible pair (largest p); returns 0 if none."""
    cdef int i, j, a, b, found = 0
    cdef double lp, best = -INFINITY
    for i in range(G):
        for j in range(i + 1, G):
            a = c.order[i]
            b = c.order[j]
            if c.ordinal and not (j == i + 1 and not _is_float_only(c, b)):
                if not (c.float_free and (_is_float_only(c, a) or _is_float_only(c, b))):
                    continue
            lp = _pair_logp(c, a, b)
            if (not found) or lp > best:
                best = lp
                pa[0] = a
                pb[0] = b
                found = 1
    plogp[0] = best
    return found


cdef void _merge_slots(Ctx *c, int a, int b) noexcept nogil:
    """Merges slot b into slot a."""
    cdef Py_ssize_t k, j
    for k in range(c.K):
        if c.group_of[k] == b:
            c.group_of[k] = a
    if c.cat:
        for j in range(c.J):
            c.gn[a * c.J + j] += c.gn[b * c.J + j]
            if c.cd.w != NULL:
                c.gw[a * c.J + j] += c.gw[b * c.J + j]
        c.gsize[a] += c.gsize[b]
    else:
        fc_moments_combine(&c.gW[a], &c.gmean[a], &c.gM2[a], &c.gN[a],
                           c.gW[b], c.gmean[b], c.gM2[b], c.gN[b])
        c.gsize[a] = c.gN[a]
    if c.gmin[b] < c.gmin[a]:
        c.gmin[a] = c.gmin[b]
    c.alive[b] = 0
    _clear_slot(c, b)
    _invalidate(c, a)
    _invalidate(c, b)


cdef int _members(Ctx *c, int g, int *codes) noexcept nogil:
    """Member codes of slot g in increasing order (missing code last)."""
    cdef int k, cnt = 0
    for k in range(c.K):
        if c.group_of[k] == g and k != c.missing:
            codes[cnt] = k
            cnt += 1
    if c.missing >= 0 and c.group_of[c.missing] == g:
        codes[cnt] = c.missing
        cnt += 1
    return cnt


cdef int _count_alive(Ctx *c) noexcept nogil:
    cdef int g, cnt = 0
    for g in range(c.K):
        if c.alive[g]:
            cnt += 1
    return cnt


# ---------------------------------------------------------------------------
# Kass step 3: re-splitting a compound group

cdef double _profile(Ctx *c, int k) noexcept nogil:
    """Sort key of a category for heuristic nominal splits."""
    cdef Py_ssize_t j, k2, top = 0
    cdef double tot = 0.0, best = -1.0, col
    if not c.cat:
        return c.cd.mean[k]
    # share of the class that is most frequent in the node data given
    for j in range(c.J):
        col = 0.0
        for k2 in range(c.K):
            col += c.cd.n[k2 * c.J + j]
        if col > best:
            best = col
            top = j
    for j in range(c.J):
        tot += c.cd.n[k * c.J + j]
    return c.cd.n[k * c.J + top] / tot if tot > 0.0 else 0.0


cdef double _split_logp(Ctx *c, const int *codes, int cnt, const char *side) noexcept nogil:
    cdef fc_test_result res
    cdef double ssb, ssw
    cdef int i
    _clear_row(c, 0)
    _clear_row(c, 1)
    for i in range(cnt):
        _add_code_to_row(c, 1 if side[i] else 0, codes[i])
    _test_rows(c, 2, c.df_cols, &res, &ssb, &ssw)
    return res.logp


cdef int _try_resplit(Ctx *c, int g) noexcept nogil:
    """Kass step 3 for slot g; returns 1 if the slot was split."""
    cdef int cnt, i, j, s, has_miss, nord, free_slot, best_found = 0
    cdef int *codes = c.codes
    cdef char *best_side
    cdef char *cur
    cdef double lp, best = INFINITY, key
    cdef long long mask, nmask
    cdef int *ordc
    cnt = _members(c, g, codes)
    if cnt < 3:
        return 0
    cur = <char *>calloc(cnt, 1)
    best_side = <char *>calloc(cnt, 1)
    ordc = <int *>malloc(cnt * sizeof(int))
    if cur == NULL or best_side == NULL or ordc == NULL:
        free(cur); free(best_side); free(ordc)
        return 0
    if c.ordinal:
        has_miss = 1 if (c.missing >= 0 and codes[cnt - 1] == c.missing) else 0
        nord = cnt - has_miss
        for s in range(1, nord):                    # cut between ordinal codes
            for j in range(0, has_miss + 1):        # missing to the left / right
                for i in range(cnt):
                    cur[i] = 1 if i >= s else 0
                if has_miss:
                    cur[cnt - 1] = <char>j
                lp = _split_logp(c, codes, cnt, cur)
                if lp < best:
                    best = lp
                    memcpy(best_side, cur, cnt)
                    best_found = 1
        if has_miss and nord >= 1:                  # missing alone
            for i in range(cnt):
                cur[i] = 1 if i == cnt - 1 else 0
            lp = _split_logp(c, codes, cnt, cur)
            if lp < best:
                best = lp
                memcpy(best_side, cur, cnt)
                best_found = 1
    elif cnt <= c.ms.exact_split_limit and cnt < 63:
        nmask = (<long long>1) << (cnt - 1)
        for mask in range(1, nmask):                # first code always on side 0
            for i in range(cnt):
                cur[i] = 1 if (i > 0 and ((mask >> (i - 1)) & 1)) else 0
            lp = _split_logp(c, codes, cnt, cur)
            if lp < best:
                best = lp
                memcpy(best_side, cur, cnt)
                best_found = 1
    else:
        for i in range(cnt):                        # order by target profile
            ordc[i] = codes[i]
        for i in range(1, cnt):
            s = ordc[i]
            key = _profile(c, s)
            j = i - 1
            while j >= 0 and _profile(c, ordc[j]) > key:
                ordc[j + 1] = ordc[j]
                j -= 1
            ordc[j + 1] = s
        for s in range(1, cnt):
            for i in range(cnt):
                cur[i] = 1 if i >= s else 0
            lp = _split_logp(c, ordc, cnt, cur)
            if lp < best:
                best = lp
                memcpy(best_side, cur, cnt)
                best_found = 1
        memcpy(codes, ordc, cnt * sizeof(int))
    free(cur)
    free(ordc)
    if not best_found or best > log(c.ms.alpha_split_merge):
        free(best_side)
        return 0
    free_slot = -1                                  # any slot not alive
    for s in range(c.K):
        if not c.alive[s] and s != g:
            free_slot = s
            break
    if free_slot < 0:
        free(best_side)
        return 0
    for i in range(cnt):
        if best_side[i]:
            c.group_of[codes[i]] = free_slot
    free(best_side)
    c.alive[free_slot] = 1
    _rebuild_slot(c, g)
    _rebuild_slot(c, free_slot)
    return 1


# ---------------------------------------------------------------------------
# Merge phases

cdef void _chaid_merging(Ctx *c) noexcept nogil:
    cdef int G, a, b, g, i, guard = 0, limit = 50 * <int>c.K + 50
    cdef double lp, log_alpha = log(c.ms.alpha_merge) if c.ms.alpha_merge > 0.0 else -INFINITY
    cdef bint again
    while guard < limit:
        guard += 1
        G = _order(c)
        if G <= 2:
            return
        if not _best_pair(c, G, &a, &b, &lp):
            return
        if not (lp > log_alpha):
            return
        if b < a:
            a, b = b, a
        _merge_slots(c, a, b)
        if not c.ms.resplit:
            continue
        if c.ms.compat == FC_COMPAT_SPSS:
            _try_resplit(c, a)
        else:
            G = _order(c)
            for i in range(G):
                if _try_resplit(c, c.order[i]):
                    break


cdef double _full_logp(Ctx *c, double *logB_out) noexcept nogil:
    """Unadjusted log p of the current groups (in order) and its adjusted value."""
    cdef fc_test_result res
    cdef double ssb, ssw
    cdef int G = _order(c), i
    for i in range(G):
        _place_slot(c, i, c.order[i])
    _test_rows(c, G, 0, &res, &ssb, &ssw)
    return res.logp


cdef int _n_categories(Ctx *c) noexcept nogil:
    cdef int k, cnt = 0
    for k in range(c.K):
        if _code_has_data(c, k):
            cnt += 1
    return cnt


cdef bint _code_has_data(Ctx *c, Py_ssize_t k) noexcept nogil:
    cdef Py_ssize_t j
    cdef double tot = 0.0
    if c.cat:
        for j in range(c.J):
            tot += c.cd.n[k * c.J + j]
        return tot > 0.0
    return c.cd.W[k] > 0.0 and c.cd.N[k] > 0.0


cdef double _log_bonferroni(Ctx *c, int ncat, int r) noexcept nogil:
    cdef int kind
    cdef double total
    if c.cd.predictor_kind == FC_NOMINAL:
        kind = FC_NOMINAL
    elif c.missing >= 0:
        kind = FC_FLOATING
    else:
        kind = FC_ORDINAL
    if c.ms.method != FC_EXHAUSTIVE:
        return fc_log_bonferroni(kind, ncat, r)
    if r >= ncat or ncat <= 1:
        return 0.0                       # nothing merged: multiplier 1
    if kind == FC_NOMINAL:
        total = ncat * (ncat * ncat - 1.0) / 6.0
    else:                                # ordinal and floating alike
        total = ncat * (ncat - 1.0) / 2.0
    return log(total)


cdef double _adjusted(Ctx *c, double logp, int ncat, int r) noexcept nogil:
    cdef double v = logp + _log_bonferroni(c, ncat, r)
    return v if v < 0.0 else 0.0


cdef void _exhaustive_merging(Ctx *c) noexcept nogil:
    cdef int G, a, b, best_G = -1
    cdef double lp, full, best = INFINITY, dummy
    cdef Py_ssize_t k
    G = _order(c)
    while True:
        if G >= 2:
            full = _full_logp(c, &dummy)
            if full < best:
                best = full
                best_G = G
                memcpy(c.snapshot, c.group_of, c.K * sizeof(int))
        if G <= 2:
            break
        if not _best_pair(c, G, &a, &b, &lp):
            break
        if b < a:
            a, b = b, a
        _merge_slots(c, a, b)
        G = _order(c)
    if best_G < 0:
        return
    memcpy(c.group_of, c.snapshot, c.K * sizeof(int))
    for k in range(c.K):
        c.alive[k] = 0
    for k in range(c.K):
        if c.group_of[k] >= 0:
            c.alive[c.group_of[k]] = 1
    for k in range(c.K):
        if c.alive[k]:
            _rebuild_slot(c, <int>k)


cdef void _spss_missing(Ctx *c, int ncat) noexcept nogil:
    """SPSS blank handling for an ordinal predictor: join the missing category
    to its most similar group, or keep it separate, by the smaller adjusted p."""
    cdef int ms = c.missing, s, g, G, best_g = -1
    cdef double lp, best = -INFINITY, joined, separate, dummy
    if ms < 0:
        return
    for s in range(c.K):                    # a free slot for the missing category
        if not c.alive[s]:
            break
    c.group_of[ms] = s
    c.alive[s] = 1
    _rebuild_slot(c, s)
    G = _order(c)
    if G <= 1:
        return
    for g in range(G):
        if c.order[g] != s:
            lp = _pair_logp(c, s, c.order[g])
            if best_g < 0 or lp > best:
                best = lp
                best_g = c.order[g]
    separate = _adjusted(c, _full_logp(c, &dummy), ncat, G)
    _merge_slots(c, best_g, s)
    joined = _adjusted(c, _full_logp(c, &dummy), ncat, G - 1)
    if separate < joined:                   # undo: keep it separate
        c.group_of[ms] = s
        c.alive[s] = 1
        _rebuild_slot(c, s)
        _rebuild_slot(c, best_g)


cdef void _merge_small(Ctx *c) noexcept nogil:
    cdef int G, i, g, small, partner, j
    cdef double size, lp, best
    if c.ms.min_child <= 0.0:
        return
    while True:
        G = _order(c)
        if G <= 1:
            return
        small = -1
        size = INFINITY
        for i in range(G):
            g = c.order[i]
            if c.gsize[g] < c.ms.min_child and c.gsize[g] < size:
                size = c.gsize[g]
                small = i
        if small < 0:
            return
        partner = -1
        best = -INFINITY
        g = c.order[small]
        for j in range(G):
            if j == small:
                continue
            if c.ordinal and not (j == small - 1 or j == small + 1):
                if not (_is_float_only(c, g) or _is_float_only(c, c.order[j])):
                    continue
            lp = _pair_logp(c, g, c.order[j])
            if partner < 0 or lp > best:
                best = lp
                partner = c.order[j]
        if partner < 0:
            return
        if partner < g:
            _merge_slots(c, partner, g)
        else:
            _merge_slots(c, g, partner)


# ---------------------------------------------------------------------------
# Entry point

cdef void fc_merge_predictor(const fc_target_info *ti, const fc_merge_settings *ms,
                             const fc_category_data *cd, int *group_of,
                             fc_merge_result *out) noexcept nogil:
    cdef Ctx c
    cdef Py_ssize_t K = cd.K, J = ti.J if ti.target_type != FC_T_CONTINUOUS else 1
    cdef Py_ssize_t k, nwork
    cdef int G, i, ncat
    cdef fc_test_result res
    cdef double ssb, ssw
    memset(out, 0, sizeof(fc_merge_result))
    memset(&c, 0, sizeof(Ctx))
    c.ti = ti
    c.ms = ms
    c.cd = cd
    c.K = K
    c.J = J
    c.cat = ti.target_type != FC_T_CONTINUOUS
    c.ordinal = cd.predictor_kind == FC_ORDINAL
    nwork = fc_work_row_effects(K, J)
    if fc_work_chi2(K, J) > nwork:
        nwork = fc_work_chi2(K, J)
    c.gn = <double *>calloc(K * J, sizeof(double))
    c.gw = <double *>calloc(K * J, sizeof(double))
    c.gW = <double *>calloc(K, sizeof(double))
    c.gmean = <double *>calloc(K, sizeof(double))
    c.gM2 = <double *>calloc(K, sizeof(double))
    c.gN = <double *>calloc(K, sizeof(double))
    c.gsize = <double *>calloc(K, sizeof(double))
    c.alive = <int *>calloc(K, sizeof(int))
    c.gmin = <int *>calloc(K, sizeof(int))
    c.group_of = <int *>calloc(K, sizeof(int))
    c.pair_logp = <double *>calloc(K * K, sizeof(double))
    c.pair_valid = <char *>calloc(K * K, 1)
    c.tab_n = <double *>calloc(K * J, sizeof(double))
    c.tab_w = <double *>calloc(K * J, sizeof(double))
    c.tW = <double *>calloc(K, sizeof(double))
    c.tmean = <double *>calloc(K, sizeof(double))
    c.tM2 = <double *>calloc(K, sizeof(double))
    c.tN = <double *>calloc(K, sizeof(double))
    c.m = <double *>calloc(K * J, sizeof(double))
    c.m2 = <double *>calloc(K * J, sizeof(double))
    c.work = <double *>calloc(nwork, sizeof(double))
    c.order = <int *>calloc(K + 1, sizeof(int))
    c.codes = <int *>calloc(K + 1, sizeof(int))
    c.snapshot = <int *>calloc(K, sizeof(int))
    if (c.gn == NULL or c.gw == NULL or c.gW == NULL or c.gmean == NULL or c.gM2 == NULL
            or c.gN == NULL or c.gsize == NULL or c.alive == NULL or c.gmin == NULL
            or c.group_of == NULL or c.pair_logp == NULL or c.pair_valid == NULL
            or c.tab_n == NULL or c.tab_w == NULL or c.tW == NULL or c.tmean == NULL
            or c.tM2 == NULL or c.tN == NULL or c.m == NULL or c.m2 == NULL
            or c.work == NULL or c.order == NULL or c.codes == NULL or c.snapshot == NULL):
        out.ok = -1
        _free(&c)
        return

    c.missing = -1
    if (c.ordinal and cd.missing_code >= 0 and cd.missing_code < K
            and _code_has_data(&c, cd.missing_code)):
        c.missing = cd.missing_code
    c.float_free = c.ordinal and ms.compat == FC_COMPAT_KASS
    c.df_cols = cd.df_cols if ms.compat == FC_COMPAT_KASS else 0
    ncat = _n_categories(&c)
    out.n_categories = ncat

    for k in range(K):                          # one slot per category with data
        c.group_of[k] = -1
        c.gmin[k] = <int>K
    for k in range(K):
        if not _code_has_data(&c, k):
            continue
        if c.ordinal and k == c.missing and ms.compat == FC_COMPAT_SPSS:
            continue                            # set aside (SPSS blank handling)
        c.group_of[k] = <int>k
        c.alive[k] = 1
        _rebuild_slot(&c, <int>k)

    if ms.method == FC_EXHAUSTIVE:
        _exhaustive_merging(&c)
    else:
        _chaid_merging(&c)
    if c.ordinal and c.missing >= 0 and ms.compat == FC_COMPAT_SPSS:
        _spss_missing(&c, ncat)
    _merge_small(&c)

    # final groups, numbered by their smallest code (missing included)
    G = _order(&c)
    _number_groups(&c, G, group_of)
    out.n_groups = G
    if G < 2:
        out.test.logp = 0.0
        out.adj_logp = 0.0
        _free(&c)
        return
    for i in range(G):
        _place_slot(&c, i, c.order[i])
    _test_rows(&c, G, 0, &res, &ssb, &ssw)
    out.test = res
    out.ss_between = ssb
    out.ss_within = ssw
    out.log_bonferroni = _log_bonferroni(&c, ncat, G)
    out.adj_logp = res.logp + out.log_bonferroni
    if out.adj_logp > 0.0:
        out.adj_logp = 0.0
    _free(&c)


cdef void _number_groups(Ctx *c, int G, int *group_of) noexcept nogil:
    """Writes group numbers 0..G-1, in order of each group's smallest code, and
    reorders c.order the same way (so tables follow the numbering)."""
    cdef int i, j, vo, vf
    cdef Py_ssize_t k
    cdef int *first = c.codes
    for i in range(G):
        first[i] = <int>c.K
        for k in range(c.K):
            if c.group_of[k] == c.order[i]:
                first[i] = <int>k
                break
    for i in range(1, G):                       # insertion sort by first code
        vo = c.order[i]
        vf = first[i]
        j = i - 1
        while j >= 0 and first[j] > vf:
            c.order[j + 1] = c.order[j]
            first[j + 1] = first[j]
            j -= 1
        c.order[j + 1] = vo
        first[j + 1] = vf
    for k in range(c.K):
        group_of[k] = -1
        if c.group_of[k] >= 0:
            for i in range(G):
                if c.order[i] == c.group_of[k]:
                    group_of[k] = i
                    break


cdef void _free(Ctx *c) noexcept nogil:
    free(c.gn); free(c.gw); free(c.gW); free(c.gmean); free(c.gM2); free(c.gN)
    free(c.gsize); free(c.alive); free(c.gmin); free(c.group_of)
    free(c.pair_logp); free(c.pair_valid); free(c.tab_n); free(c.tab_w)
    free(c.tW); free(c.tmean); free(c.tM2); free(c.tN); free(c.m); free(c.m2)
    free(c.work); free(c.order); free(c.codes); free(c.snapshot)


# ---------------------------------------------------------------------------
# Test function (tests only)

def _test_merge(n=None, w=None, W=None, mean=None, M2=None, N=None, *,
                str predictor="nominal", int missing_code=-1, str target="nominal",
                str chi2="pearson", scores=None, str method="chaid", str compat="kass",
                double alpha_merge=0.05, bint resplit=False, double alpha_split_merge=0.049,
                double min_child=0.0, int df_cols=0, int exact_split_limit=12,
                double eps=1e-3, int max_iter=100):
    """Merges one predictor. Categorical target: n (K x J), optional w;
    continuous target: W, mean, M2, N (length K)."""
    cdef fc_target_info ti
    cdef fc_merge_settings ms
    cdef fc_category_data cd
    cdef fc_merge_result res
    cdef const double[:, ::1] nv, wv
    cdef const double[::1] Wv, mv, M2v, Nv
    cdef double[::1] sv
    cdef int[::1] gv
    cdef Py_ssize_t K
    import array as _array
    memset(&ti, 0, sizeof(ti))
    memset(&cd, 0, sizeof(cd))
    ti.target_type = {"nominal": FC_T_NOMINAL, "ordinal": FC_T_ORDINAL,
                      "continuous": FC_T_CONTINUOUS}[target]
    ti.chi2_kind = FC_PEARSON if chi2 == "pearson" else FC_LIKELIHOOD
    ti.eps = eps
    ti.max_iter = max_iter
    if ti.target_type == FC_T_CONTINUOUS:
        Wv = W
        mv = mean
        M2v = M2
        Nv = N
        K = Wv.shape[0]
        ti.J = 1
        cd.W = &Wv[0]
        cd.mean = &mv[0]
        cd.M2 = &M2v[0]
        cd.N = &Nv[0]
    else:
        nv = n
        K = nv.shape[0]
        ti.J = nv.shape[1]
        cd.n = &nv[0, 0]
        if w is not None:
            wv = w
            cd.w = &wv[0, 0]
    sv = _array.array("d", list(scores) if scores is not None else [j + 1.0 for j in range(ti.J)])
    ti.scores = &sv[0]
    ms.method = FC_EXHAUSTIVE if method == "exhaustive" else FC_CHAID
    ms.compat = FC_COMPAT_SPSS if compat == "spss" else FC_COMPAT_KASS
    ms.alpha_merge = alpha_merge
    ms.resplit = resplit
    ms.alpha_split_merge = alpha_split_merge
    ms.min_child = min_child
    ms.exact_split_limit = exact_split_limit
    cd.K = K
    cd.predictor_kind = FC_ORDINAL if predictor == "ordinal" else FC_NOMINAL
    cd.missing_code = missing_code
    cd.df_cols = df_cols
    gv = _array.array("i", [0] * K)
    with nogil:
        fc_merge_predictor(&ti, &ms, &cd, &gv[0], &res)
    if res.ok < 0:
        raise MemoryError()
    return {"group_of": list(gv), "n_groups": res.n_groups,
            "n_categories": res.n_categories, "stat": res.test.stat,
            "df": res.test.df, "df2": res.test.df2, "logp": res.test.logp,
            "log_bonferroni": res.log_bonferroni, "adj_logp": res.adj_logp,
            "ss_between": res.ss_between, "ss_within": res.ss_within}
