# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
#
# The compiled tree grower (see _grow.pxd).
#
# Sources: Kass (1980), step 4: the predictor with the smallest Bonferroni-
# adjusted p-value splits the node if that p-value is at most alpha_split;
# IBM SPSS Modeler Algorithms Guide, "CHAID Algorithms", "Splitting Nodes" and
# "Stopping Rules": a node is not split when it is pure, when it has fewer
# rows (sum of frequency weights) than min_parent, when the tree has reached
# max_depth, or when no predictor gives two groups (child sizes are enforced
# by the merging step, see _merge.pyx). Choices where the sources are silent
# (design record, section 2, "Tree growing"):
# - nodes are grown breadth first; a split that would take the tree past
#   max_nodes is not made, and growing continues with the next node;
# - equal adjusted p-values: the smaller unadjusted p-value wins, then the
#   lower predictor position.

from libc.math cimport INFINITY, NAN, log
from libc.stdlib cimport calloc, free, malloc, realloc
from libc.string cimport memcpy, memset

from ._distributions cimport FC_ORDINAL
from ._merge cimport FC_T_CONTINUOUS, fc_merge_predictor
from ._random cimport fc_choose_subset, fc_rng, fc_rng_seed
from ._stats cimport fc_moments_combine
from ._tables cimport (
    fc_count_chunk,
    fc_count_table,
    fc_moment_chunk,
    fc_moment_table,
    fc_partition,
)


# ---------------------------------------------------------------------------
# Memory


cdef int fc_scratch_init(fc_scratch *s, Py_ssize_t Kmax, Py_ssize_t J) noexcept nogil:
    cdef Py_ssize_t KJ = Kmax * J
    cdef Py_ssize_t ntmp = 2 * KJ if 2 * KJ > 4 * Kmax else 4 * Kmax
    memset(s, 0, sizeof(fc_scratch))
    s.Kmax = Kmax
    s.J = J
    s.n = <double *>malloc(KJ * sizeof(double))
    s.w = <double *>malloc(KJ * sizeof(double))
    s.tmp = <double *>malloc(ntmp * sizeof(double))
    s.W = <double *>malloc(4 * Kmax * sizeof(double))
    s.group_of = <int *>malloc(Kmax * sizeof(int))
    if s.n == NULL or s.w == NULL or s.tmp == NULL or s.W == NULL or s.group_of == NULL:
        fc_scratch_free(s)
        return FC_NO_MEMORY
    s.mean = s.W + Kmax
    s.M2 = s.W + 2 * Kmax
    s.N = s.W + 3 * Kmax
    return FC_OK


cdef void fc_scratch_free(fc_scratch *s) noexcept nogil:
    free(s.n)
    free(s.w)
    free(s.tmp)
    free(s.W)
    free(s.group_of)
    memset(s, 0, sizeof(fc_scratch))


cdef int fc_tree_init(fc_tree *t, Py_ssize_t vdim) noexcept nogil:
    memset(t, 0, sizeof(fc_tree))
    t.vdim = vdim
    return FC_OK


cdef void fc_tree_free(fc_tree *t) noexcept nogil:
    free(t.parent)
    free(t.depth)
    free(t.feature)
    free(t.n_children)
    free(t.reason)
    free(t.first_child)
    free(t.map_offset)
    free(t.row_start)
    free(t.row_end)
    free(t.value)
    free(t.split)
    free(t.map)
    memset(t, 0, sizeof(fc_tree))


cdef bint _grow_array(void **p, Py_ssize_t n, Py_ssize_t size) noexcept nogil:
    cdef void *q = realloc(p[0], n * size)
    if q == NULL:
        return False
    p[0] = q
    return True


cdef int _tree_reserve(fc_tree *t, Py_ssize_t need) noexcept nogil:
    cdef Py_ssize_t cap
    if need <= t.cap:
        return FC_OK
    cap = t.cap * 2 if t.cap > 0 else 64
    while cap < need:
        cap *= 2
    if not (_grow_array(<void **>&t.parent, cap, sizeof(int))
            and _grow_array(<void **>&t.depth, cap, sizeof(int))
            and _grow_array(<void **>&t.feature, cap, sizeof(int))
            and _grow_array(<void **>&t.n_children, cap, sizeof(int))
            and _grow_array(<void **>&t.reason, cap, sizeof(int))
            and _grow_array(<void **>&t.first_child, cap, sizeof(Py_ssize_t))
            and _grow_array(<void **>&t.map_offset, cap, sizeof(Py_ssize_t))
            and _grow_array(<void **>&t.row_start, cap, sizeof(Py_ssize_t))
            and _grow_array(<void **>&t.row_end, cap, sizeof(Py_ssize_t))
            and _grow_array(<void **>&t.value, cap * t.vdim, sizeof(double))
            and _grow_array(<void **>&t.split, cap * FC_NSPLIT, sizeof(double))):
        return FC_NO_MEMORY
    t.cap = cap
    return FC_OK


cdef Py_ssize_t fc_tree_add_node(fc_tree *t, int parent, int depth, Py_ssize_t start,
                                 Py_ssize_t end) noexcept nogil:
    cdef Py_ssize_t i = t.n_nodes, k
    if _tree_reserve(t, i + 1) != FC_OK:
        return FC_NO_MEMORY
    t.parent[i] = parent
    t.depth[i] = depth
    t.feature[i] = -1
    t.n_children[i] = 0
    t.reason[i] = -1
    t.first_child[i] = -1
    t.map_offset[i] = -1
    t.row_start[i] = start
    t.row_end[i] = end
    for k in range(t.vdim):
        t.value[i * t.vdim + k] = 0.0
    for k in range(FC_NSPLIT):
        t.split[i * FC_NSPLIT + k] = NAN
    t.n_nodes = i + 1
    return i


cdef Py_ssize_t _map_append(fc_tree *t, const int *m, Py_ssize_t K) noexcept nogil:
    cdef Py_ssize_t cap, off = t.map_len
    if off + K > t.map_cap:
        cap = t.map_cap * 2 if t.map_cap > 0 else 1024
        while cap < off + K:
            cap *= 2
        if not _grow_array(<void **>&t.map, cap, sizeof(int)):
            return FC_NO_MEMORY
        t.map_cap = cap
    memcpy(t.map + off, m, K * sizeof(int))
    t.map_len = off + K
    return off


# ---------------------------------------------------------------------------
# One node


cdef void fc_node_summary(const fc_data *d, const fc_grow_settings *gs, fc_scratch *s,
                          const code_t *zeros, const Py_ssize_t *rows,
                          Py_ssize_t start, Py_ssize_t end, double *value) noexcept nogil:
    cdef Py_ssize_t J = gs.ti.J, j
    if gs.ti.target_type == FC_T_CONTINUOUS:
        fc_moment_table(zeros, d.yv, d.f, d.cw, rows, start, end, gs.chunk_size, 1,
                        &value[0], &value[1], &value[2], &value[3], s.tmp)
    else:
        fc_count_table(zeros, d.yc, d.f, d.cw, rows, start, end, gs.chunk_size, 1, J,
                       value, value + J if d.cw != NULL else NULL, s.tmp)
        if d.cw == NULL:
            for j in range(J):
                value[J + j] = value[j]


cdef int _merge_tables(const fc_data *d, const fc_grow_settings *gs, fc_scratch *s,
                       Py_ssize_t p, int df_cols, int *group_of,
                       fc_merge_result *res) noexcept nogil:
    # merging of predictor p from the tables in s (n / w, or W / mean / M2 / N)
    cdef Py_ssize_t K = d.n_codes[p], J = gs.ti.J, k, j
    cdef fc_category_data cd
    cdef int with_data = 0
    cdef double tot
    memset(&cd, 0, sizeof(cd))
    memset(res, 0, sizeof(fc_merge_result))
    for k in range(K):
        group_of[k] = -1
    if gs.ti.target_type == FC_T_CONTINUOUS:
        for k in range(K):
            if s.W[k] > 0 and s.N[k] > 0:
                with_data += 1
        cd.W = s.W
        cd.mean = s.mean
        cd.M2 = s.M2
        cd.N = s.N
    else:
        for k in range(K):
            tot = 0.0
            for j in range(J):
                tot += s.n[k * J + j]
            if tot > 0:
                with_data += 1
        cd.n = s.n
        cd.w = s.w if d.cw != NULL else NULL
    if with_data < 2:
        return 0
    cd.K = K
    cd.predictor_kind = d.kind[p]
    cd.missing_code = d.missing_code[p]
    cd.df_cols = df_cols
    fc_merge_predictor(&gs.ti, &gs.ms, &cd, group_of, res)
    if res.ok < 0:
        return FC_NO_MEMORY
    return res.n_groups


cdef int fc_eval_predictor(const fc_data *d, const fc_grow_settings *gs, fc_scratch *s,
                           Py_ssize_t p, const Py_ssize_t *rows, Py_ssize_t start,
                           Py_ssize_t end, int df_cols, int *group_of,
                           fc_merge_result *res) noexcept nogil:
    cdef Py_ssize_t K = d.n_codes[p]
    cdef const code_t *xcol = d.x + p * d.n_rows
    if gs.ti.target_type == FC_T_CONTINUOUS:
        fc_moment_table(xcol, d.yv, d.f, d.cw, rows, start, end, gs.chunk_size, K,
                        s.W, s.mean, s.M2, s.N, s.tmp)
    else:
        fc_count_table(xcol, d.yc, d.f, d.cw, rows, start, end, gs.chunk_size, K,
                       gs.ti.J, s.n, s.w if d.cw != NULL else NULL, s.tmp)
    return _merge_tables(d, gs, s, p, df_cols, group_of, res)


cdef Py_ssize_t fc_chunk_table_size(const fc_grow_settings *gs, Py_ssize_t K) noexcept nogil:
    if gs.ti.target_type == FC_T_CONTINUOUS:
        return 4 * K
    return 2 * K * gs.ti.J


cdef void fc_chunk_tables(const fc_data *d, const fc_grow_settings *gs, Py_ssize_t p,
                          const Py_ssize_t *rows, Py_ssize_t start, Py_ssize_t end,
                          Py_ssize_t c0, Py_ssize_t c1, double *buf) noexcept nogil:
    cdef Py_ssize_t K = d.n_codes[p], J = gs.ti.J, c
    cdef Py_ssize_t size = fc_chunk_table_size(gs, K)
    cdef const code_t *xcol = d.x + p * d.n_rows
    cdef double *b
    for c in range(c0, c1):
        b = buf + (c - c0) * size
        if gs.ti.target_type == FC_T_CONTINUOUS:
            fc_moment_chunk(xcol, d.yv, d.f, d.cw, rows, start, end, c, gs.chunk_size, K,
                            b, b + K, b + 2 * K, b + 3 * K)
        else:
            fc_count_chunk(xcol, d.yc, d.f, d.cw, rows, start, end, c, gs.chunk_size, K, J,
                           b, b + K * J if d.cw != NULL else NULL)


cdef int fc_eval_from_chunks(const fc_data *d, const fc_grow_settings *gs, fc_scratch *s,
                             Py_ssize_t p, const double *buf, Py_ssize_t nc, int df_cols,
                             int *group_of, fc_merge_result *res) noexcept nogil:
    # the same additions, in the same order, as fc_count_table / fc_moment_table
    cdef Py_ssize_t K = d.n_codes[p], J = gs.ti.J, c, k
    cdef Py_ssize_t size = fc_chunk_table_size(gs, K), KJ = K * J
    cdef const double *b
    if gs.ti.target_type == FC_T_CONTINUOUS:
        for k in range(K):
            s.W[k] = 0.0
            s.mean[k] = 0.0
            s.M2[k] = 0.0
            s.N[k] = 0.0
        for c in range(nc):
            b = buf + c * size
            for k in range(K):
                fc_moments_combine(&s.W[k], &s.mean[k], &s.M2[k], &s.N[k],
                                   b[k], b[K + k], b[2 * K + k], b[3 * K + k])
    else:
        memset(s.n, 0, KJ * sizeof(double))
        if d.cw != NULL:
            memset(s.w, 0, KJ * sizeof(double))
        for c in range(nc):
            b = buf + c * size
            for k in range(KJ):
                s.n[k] += b[k]
            if d.cw != NULL:
                for k in range(KJ):
                    s.w[k] += b[KJ + k]
    return _merge_tables(d, gs, s, p, df_cols, group_of, res)


cdef void fc_split_map(const fc_data *d, Py_ssize_t p, const int *group_of,
                       int *out) noexcept nogil:
    cdef Py_ssize_t K = d.n_codes[p], k, i
    cdef int mc = d.missing_code[p], g
    for k in range(K):
        out[k] = group_of[k]
    if d.kind[p] != FC_ORDINAL:
        return
    for k in range(mc if 0 <= mc < K else K):
        if group_of[k] >= 0:
            continue
        g = -1
        i = k - 1
        while i >= 0 and g < 0:          # lower neighbour with data
            g = group_of[i]
            i -= 1
        i = k + 1
        while g < 0 and i < mc:          # else upper neighbour
            g = group_of[i]
            i += 1
        out[k] = g


# ---------------------------------------------------------------------------
# The steps of one node


cdef int fc_node_prepare(const fc_data *d, const fc_grow_settings *gs, fc_scratch *s,
                         const code_t *zeros, const Py_ssize_t *rows, fc_tree *t,
                         Py_ssize_t node, int *present) noexcept nogil:
    cdef Py_ssize_t J = gs.ti.J, k
    cdef double *value = t.value + node * t.vdim
    cdef double size
    cdef int npresent = 0
    fc_node_summary(d, gs, s, zeros, rows, t.row_start[node], t.row_end[node], value)
    if gs.ti.target_type == FC_T_CONTINUOUS:
        size = value[3]
        npresent = 2 if value[2] > 0 else 1
    else:
        size = 0.0
        for k in range(J):
            size += value[k]
            if value[k] > 0:
                npresent += 1
    present[0] = npresent
    if gs.max_depth >= 0 and t.depth[node] >= gs.max_depth:
        return FC_R_DEPTH
    if size < gs.min_parent:
        return FC_R_MIN_PARENT
    if npresent <= 1:
        return FC_R_PURE
    return FC_R_SPLIT


cdef int fc_node_predictors(const fc_data *d, const fc_grow_settings *gs, Py_ssize_t node,
                            unsigned char *mask) noexcept nogil:
    cdef Py_ssize_t p
    cdef int q = 0, k, i
    cdef int *pool
    cdef int *chosen
    cdef int *tmp
    cdef fc_rng rng
    for p in range(d.P):
        mask[p] = 1 if gs.use_predictor == NULL or gs.use_predictor[p] != 0 else 0
        q += mask[p]
    if gs.node_k <= 0 or gs.node_k >= q:
        return q
    k = gs.node_k
    pool = <int *>malloc(3 * (q + 1) * sizeof(int))
    if pool == NULL:
        return FC_NO_MEMORY
    chosen = pool + q + 1
    tmp = chosen + q + 1
    i = 0
    for p in range(d.P):
        if mask[p]:
            pool[i] = <int>p
            i += 1
        mask[p] = 0
    fc_rng_seed(&rng, gs.seed, gs.stream + <uint64_t>node)
    fc_choose_subset(&rng, q, k, chosen, tmp)
    for i in range(k):
        mask[pool[chosen[i]]] = 1
    free(pool)
    return k


cdef bint fc_better(const fc_merge_result *a, Py_ssize_t pa, const fc_merge_result *b,
                    Py_ssize_t pb) noexcept nogil:
    if pb < 0:
        return True
    if a.adj_logp != b.adj_logp:
        return a.adj_logp < b.adj_logp
    if a.test.logp != b.test.logp:
        return a.test.logp < b.test.logp
    return pa < pb


cdef int fc_node_best(const fc_data *d, const fc_grow_settings *gs, fc_scratch *s,
                      const Py_ssize_t *rows, const fc_tree *t, Py_ssize_t node, int present,
                      Py_ssize_t *best_p, fc_merge_result *best, int *best_group,
                      int *group_tmp, const int *cancel) noexcept nogil:
    cdef Py_ssize_t p
    cdef int g
    cdef fc_merge_result res
    cdef bint cont = gs.ti.target_type == FC_T_CONTINUOUS
    cdef unsigned char *mask = <unsigned char *>malloc(d.P + 1)
    best_p[0] = -1
    if mask == NULL:
        return FC_NO_MEMORY
    if fc_node_predictors(d, gs, node, mask) < 0:
        free(mask)
        return FC_NO_MEMORY
    for p in range(d.P):
        if mask[p] == 0:
            continue
        if cancel != NULL and cancel[0] != 0:
            free(mask)
            return FC_CANCELLED
        g = fc_eval_predictor(d, gs, s, p, rows, t.row_start[node], t.row_end[node],
                              0 if cont else present, group_tmp, &res)
        if g < 0:
            free(mask)
            return g
        if g < 2:
            continue
        if fc_better(&res, p, best, best_p[0]):
            best_p[0] = p
            best[0] = res
            memcpy(best_group, group_tmp, d.n_codes[p] * sizeof(int))
    free(mask)
    return FC_OK


cdef int fc_node_decide(const fc_grow_settings *gs, fc_tree *t, Py_ssize_t node,
                        int reason, Py_ssize_t best_p,
                        const fc_merge_result *best) noexcept nogil:
    cdef double log_alpha = log(gs.alpha_split) if gs.alpha_split > 0 else -INFINITY
    if reason == FC_R_SPLIT:
        if gs.max_nodes > 0 and t.n_nodes + 2 > gs.max_nodes:
            reason = FC_R_MAX_NODES
        elif best_p < 0:
            reason = FC_R_NO_PREDICTOR
        elif not (best.adj_logp <= log_alpha):
            reason = FC_R_NOT_SIGNIFICANT
        elif gs.max_nodes > 0 and t.n_nodes + best.n_groups > gs.max_nodes:
            reason = FC_R_MAX_NODES
    t.reason[node] = reason
    return reason


cdef int fc_node_split(const fc_data *d, fc_tree *t, Py_ssize_t node, Py_ssize_t best_p,
                       const int *best_group, const fc_merge_result *best,
                       int *mapbuf) noexcept nogil:
    cdef Py_ssize_t off, child, c
    cdef int r = best.n_groups
    cdef double *sp
    fc_split_map(d, best_p, best_group, mapbuf)
    off = _map_append(t, mapbuf, d.n_codes[best_p])
    if off < 0:
        return FC_NO_MEMORY
    child = t.n_nodes
    for c in range(r):
        if fc_tree_add_node(t, <int>node, t.depth[node] + 1, -1, -1) < 0:
            return FC_NO_MEMORY
    t.feature[node] = <int>best_p
    t.n_children[node] = r
    t.first_child[node] = child
    t.map_offset[node] = off
    sp = t.split + node * FC_NSPLIT
    sp[FC_S_STAT] = best.test.stat
    sp[FC_S_DF] = best.test.df
    sp[FC_S_DF2] = best.test.df2
    sp[FC_S_LOGP] = best.test.logp
    sp[FC_S_ADJ_LOGP] = best.adj_logp
    sp[FC_S_LOG_BONF] = best.log_bonferroni
    sp[FC_S_SSB] = best.ss_between
    sp[FC_S_SSW] = best.ss_within
    sp[FC_S_NCAT] = best.n_categories
    return FC_OK


cdef int fc_node_partition(const fc_data *d, Py_ssize_t *rows, fc_tree *t,
                           Py_ssize_t node, Py_ssize_t *offsets,
                           Py_ssize_t *tmp) noexcept nogil:
    cdef Py_ssize_t p = t.feature[node], c, child = t.first_child[node]
    cdef int r = t.n_children[node]
    if fc_partition(rows, t.row_start[node], t.row_end[node], d.x + p * d.n_rows,
                    t.map + t.map_offset[node], r, offsets, tmp) != 0:
        return FC_INTERNAL
    for c in range(r):
        t.row_start[child + c] = offsets[c]
        t.row_end[child + c] = offsets[c + 1]
    return FC_OK


# ---------------------------------------------------------------------------
# The tree (sequential path)


cdef int fc_grow(const fc_data *d, const fc_grow_settings *gs, Py_ssize_t *rows,
                 fc_tree *t, Py_ssize_t first_node, const int *cancel) noexcept nogil:
    cdef Py_ssize_t P = d.P, J = gs.ti.J
    cdef Py_ssize_t Kmax = 2, node, p, best_p
    cdef bint cont = gs.ti.target_type == FC_T_CONTINUOUS
    cdef fc_scratch s
    cdef code_t *zeros = NULL
    cdef Py_ssize_t *tmp_rows = NULL
    cdef Py_ssize_t *offsets = NULL
    cdef int *best_group = NULL
    cdef int *mapbuf = NULL
    cdef int status = FC_OK, reason, present
    cdef fc_merge_result best

    for p in range(P):
        if d.n_codes[p] > Kmax:
            Kmax = d.n_codes[p]
    if fc_scratch_init(&s, Kmax, J if not cont else 1) != FC_OK:
        return FC_NO_MEMORY
    zeros = <code_t *>calloc(d.n_rows if d.n_rows > 0 else 1, sizeof(code_t))
    tmp_rows = <Py_ssize_t *>malloc((d.n_rows if d.n_rows > 0 else 1) * sizeof(Py_ssize_t))
    offsets = <Py_ssize_t *>malloc((Kmax + 1) * sizeof(Py_ssize_t))
    best_group = <int *>malloc(Kmax * sizeof(int))
    mapbuf = <int *>malloc(Kmax * sizeof(int))
    if zeros == NULL or tmp_rows == NULL or offsets == NULL or best_group == NULL or mapbuf == NULL:
        status = FC_NO_MEMORY

    node = first_node
    while status == FC_OK and node < t.n_nodes:
        if cancel != NULL and cancel[0] != 0:
            status = FC_CANCELLED
            break
        reason = fc_node_prepare(d, gs, &s, zeros, rows, t, node, &present)
        best_p = -1
        memset(&best, 0, sizeof(best))
        if reason == FC_R_SPLIT and not (gs.max_nodes > 0 and t.n_nodes + 2 > gs.max_nodes):
            status = fc_node_best(d, gs, &s, rows, t, node, present, &best_p, &best,
                                  best_group, s.group_of, cancel)
            if status != FC_OK:
                break
        if fc_node_decide(gs, t, node, reason, best_p, &best) == FC_R_SPLIT:
            status = fc_node_split(d, t, node, best_p, best_group, &best, mapbuf)
            if status == FC_OK:
                status = fc_node_partition(d, rows, t, node, offsets, tmp_rows)
        node += 1

    fc_scratch_free(&s)
    free(zeros)
    free(tmp_rows)
    free(offsets)
    free(best_group)
    free(mapbuf)
    return status
