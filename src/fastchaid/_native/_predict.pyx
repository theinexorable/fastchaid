# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
#
# Routing rows through a fitted tree (see _predict.pxd).


cdef void fc_apply(const int *feature, const Py_ssize_t *first_child,
                   const Py_ssize_t *map_offset, const int *map,
                   const code_t *x, Py_ssize_t n, Py_ssize_t start, Py_ssize_t end,
                   Py_ssize_t *out) noexcept nogil:
    cdef Py_ssize_t t, node
    cdef int p, c
    for t in range(start, end):
        node = 0
        p = feature[0]
        while p >= 0:
            c = map[map_offset[node] + x[p * n + t]]
            if c < 0:
                break
            node = first_child[node] + c
            p = feature[node]
        out[t] = node


cdef void fc_reroute(const int *feature, const Py_ssize_t *first_child,
                     const Py_ssize_t *map_offset, const int *map,
                     const code_t *x, Py_ssize_t n, const Py_ssize_t *rows,
                     const Py_ssize_t *start, Py_ssize_t m, int j, int k,
                     Py_ssize_t *out) noexcept nogil:
    cdef Py_ssize_t i, node, r
    cdef int p, c, code
    for i in range(m):
        r = rows[i]
        node = start[i]
        p = feature[node]
        while p >= 0:
            code = k if p == j else x[p * n + r]
            c = map[map_offset[node] + code]
            if c < 0:
                break
            node = first_child[node] + c
            p = feature[node]
        out[i] = node
