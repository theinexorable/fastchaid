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


cdef int fc_jweights(const int *feature, const Py_ssize_t *first_child, const int *n_children,
                     const Py_ssize_t *map_offset, const int *map, const code_t *x,
                     Py_ssize_t n, const Py_ssize_t *rows, const Py_ssize_t *start,
                     const double *f, Py_ssize_t m, int j, double *w_end, double *w_jstop,
                     Py_ssize_t *stack) noexcept nogil:
    cdef Py_ssize_t i, v, r, top, c
    cdef int p, ch
    cdef double fr
    for i in range(m):
        r = rows[i]
        fr = f[i]
        stack[0] = start[i]
        top = 1
        while top > 0:
            top -= 1
            v = stack[top]
            p = feature[v]
            if p < 0:
                w_end[v] += fr
            elif p == j:
                w_jstop[v] += fr
                for c in range(n_children[v]):
                    stack[top] = first_child[v] + c
                    top += 1
            else:
                ch = map[map_offset[v] + x[p * n + r]]
                if ch < 0:
                    w_end[v] += fr
                else:
                    stack[top] = first_child[v] + ch
                    top += 1
    return 0
