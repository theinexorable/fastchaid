# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
#
# Summary tables over a node's rows and in-place regrouping (see _tables.pxd).
# Functions whose names start with _test_ are used by the test suite only.

from libc.stdlib cimport free, malloc
from libc.string cimport memcpy, memset

from ._stats cimport fc_moments_combine


cdef Py_ssize_t fc_n_chunks(Py_ssize_t start, Py_ssize_t end, Py_ssize_t chunk_size) noexcept nogil:
    if end <= start:
        return 0
    return (end - start + chunk_size - 1) // chunk_size


cdef void fc_count_chunk(const code_t *xcol, const int *y, const double *f,
                         const double *cw, const Py_ssize_t *rows,
                         Py_ssize_t start, Py_ssize_t end, Py_ssize_t chunk,
                         Py_ssize_t chunk_size, Py_ssize_t K, Py_ssize_t J,
                         double *n, double *w) noexcept nogil:
    cdef Py_ssize_t a = start + chunk * chunk_size
    cdef Py_ssize_t b = a + chunk_size
    cdef Py_ssize_t t, r, cell
    cdef double fr
    if b > end:
        b = end
    memset(n, 0, K * J * sizeof(double))
    if w != NULL:
        memset(w, 0, K * J * sizeof(double))
    for t in range(a, b):
        r = rows[t]
        cell = <Py_ssize_t>xcol[r] * J + y[r]
        fr = f[r] if f != NULL else 1.0
        n[cell] += fr
        if w != NULL:
            w[cell] += (cw[r] if cw != NULL else 1.0) * fr


cdef void fc_count_table(const code_t *xcol, const int *y, const double *f,
                         const double *cw, const Py_ssize_t *rows,
                         Py_ssize_t start, Py_ssize_t end, Py_ssize_t chunk_size,
                         Py_ssize_t K, Py_ssize_t J, double *n, double *w,
                         double *tmp) noexcept nogil:
    cdef Py_ssize_t c, k, size = K * J, nc = fc_n_chunks(start, end, chunk_size)
    cdef double *tn = tmp
    cdef double *tw = tmp + size
    memset(n, 0, size * sizeof(double))
    if w != NULL:
        memset(w, 0, size * sizeof(double))
    for c in range(nc):
        fc_count_chunk(xcol, y, f, cw, rows, start, end, c, chunk_size, K, J,
                       tn, tw if w != NULL else NULL)
        for k in range(size):
            n[k] += tn[k]
        if w != NULL:
            for k in range(size):
                w[k] += tw[k]


cdef void fc_moment_chunk(const code_t *xcol, const double *y, const double *f,
                          const double *cw, const Py_ssize_t *rows,
                          Py_ssize_t start, Py_ssize_t end, Py_ssize_t chunk,
                          Py_ssize_t chunk_size, Py_ssize_t K, double *W,
                          double *mean, double *M2, double *N) noexcept nogil:
    cdef Py_ssize_t a = start + chunk * chunk_size
    cdef Py_ssize_t b = a + chunk_size
    cdef Py_ssize_t t, r, k
    cdef double fr, wf, dev
    if b > end:
        b = end
    memset(W, 0, K * sizeof(double))
    memset(mean, 0, K * sizeof(double))
    memset(M2, 0, K * sizeof(double))
    memset(N, 0, K * sizeof(double))
    for t in range(a, b):                 # pass 1: weighted sums
        r = rows[t]
        k = xcol[r]
        fr = f[r] if f != NULL else 1.0
        wf = (cw[r] if cw != NULL else 1.0) * fr
        W[k] += wf
        N[k] += fr
        mean[k] += wf * y[r]
    for k in range(K):
        if W[k] > 0.0:
            mean[k] /= W[k]
    for t in range(a, b):                 # pass 2: squared deviations
        r = rows[t]
        k = xcol[r]
        wf = (cw[r] if cw != NULL else 1.0) * (f[r] if f != NULL else 1.0)
        dev = y[r] - mean[k]
        M2[k] += wf * dev * dev


cdef void fc_moment_table(const code_t *xcol, const double *y, const double *f,
                          const double *cw, const Py_ssize_t *rows,
                          Py_ssize_t start, Py_ssize_t end, Py_ssize_t chunk_size,
                          Py_ssize_t K, double *W, double *mean, double *M2,
                          double *N, double *tmp) noexcept nogil:
    cdef Py_ssize_t c, k, nc = fc_n_chunks(start, end, chunk_size)
    memset(W, 0, K * sizeof(double))
    memset(mean, 0, K * sizeof(double))
    memset(M2, 0, K * sizeof(double))
    memset(N, 0, K * sizeof(double))
    for c in range(nc):
        fc_moment_chunk(xcol, y, f, cw, rows, start, end, c, chunk_size, K,
                        tmp, tmp + K, tmp + 2 * K, tmp + 3 * K)
        for k in range(K):
            fc_moments_combine(&W[k], &mean[k], &M2[k], &N[k],
                               tmp[k], tmp[K + k], tmp[2 * K + k], tmp[3 * K + k])


cdef int fc_partition(Py_ssize_t *rows, Py_ssize_t start, Py_ssize_t end,
                      const code_t *xcol, const int *code_child, int n_children,
                      Py_ssize_t *offsets, Py_ssize_t *tmp) noexcept nogil:
    cdef Py_ssize_t t, r, c
    cdef Py_ssize_t *pos
    cdef int ch
    for c in range(n_children + 1):
        offsets[c] = 0
    for t in range(start, end):           # counts per child
        ch = code_child[xcol[rows[t]]]
        if ch < 0 or ch >= n_children:
            return -1
        offsets[ch + 1] += 1
    offsets[0] = start
    for c in range(n_children):
        offsets[c + 1] += offsets[c]
    # write positions: reuse a small array on the heap
    pos = <Py_ssize_t *>malloc((n_children + 1) * sizeof(Py_ssize_t))
    if pos == NULL:
        return -2
    for c in range(n_children):
        pos[c] = offsets[c] - start
    for t in range(start, end):
        r = rows[t]
        ch = code_child[xcol[r]]
        tmp[pos[ch]] = r
        pos[ch] += 1
    memcpy(rows + start, tmp, (end - start) * sizeof(Py_ssize_t))
    free(pos)
    return 0


# ---------------------------------------------------------------------------
# Test functions (tests only). Output arrays are passed in by the caller.

def _test_count_table(const code_t[::1] x, const int[::1] y, f, cw,
                      const Py_ssize_t[::1] rows, Py_ssize_t start, Py_ssize_t end,
                      double[:, ::1] n, double[:, ::1] w, double[:, ::1] tmp,
                      Py_ssize_t chunk_size=FC_CHUNK, bint with_w=True):
    cdef const double[::1] fv, cv
    cdef const double *fp = NULL
    cdef const double *cp = NULL
    if f is not None:
        fv = f
        fp = &fv[0]
    if cw is not None:
        cv = cw
        cp = &cv[0]
    fc_count_table(&x[0], &y[0], fp, cp, &rows[0], start, end, chunk_size,
                   n.shape[0], n.shape[1], &n[0, 0], &w[0, 0] if with_w else NULL,
                   &tmp[0, 0])


def _test_count_chunk(const code_t[::1] x, const int[::1] y, f, cw,
                      const Py_ssize_t[::1] rows, Py_ssize_t start, Py_ssize_t end,
                      Py_ssize_t chunk, Py_ssize_t chunk_size,
                      double[:, ::1] n, double[:, ::1] w):
    cdef const double[::1] fv, cv
    cdef const double *fp = NULL
    cdef const double *cp = NULL
    if f is not None:
        fv = f
        fp = &fv[0]
    if cw is not None:
        cv = cw
        cp = &cv[0]
    fc_count_chunk(&x[0], &y[0], fp, cp, &rows[0], start, end, chunk, chunk_size,
                   n.shape[0], n.shape[1], &n[0, 0], &w[0, 0])


def _test_moment_table(const code_t[::1] x, const double[::1] y, f, cw,
                       const Py_ssize_t[::1] rows, Py_ssize_t start, Py_ssize_t end,
                       double[:, ::1] out, double[:, ::1] tmp,
                       Py_ssize_t chunk_size=FC_CHUNK):
    """out rows: W, mean, M2, N (K columns each)."""
    cdef const double[::1] fv, cv
    cdef const double *fp = NULL
    cdef const double *cp = NULL
    if f is not None:
        fv = f
        fp = &fv[0]
    if cw is not None:
        cv = cw
        cp = &cv[0]
    cdef Py_ssize_t K = out.shape[1]
    fc_moment_table(&x[0], &y[0], fp, cp, &rows[0], start, end, chunk_size, K,
                    &out[0, 0], &out[1, 0], &out[2, 0], &out[3, 0], &tmp[0, 0])


def _test_partition(Py_ssize_t[::1] rows, Py_ssize_t start, Py_ssize_t end,
                    const code_t[::1] x, const int[::1] code_child, int n_children,
                    Py_ssize_t[::1] offsets, Py_ssize_t[::1] tmp):
    return fc_partition(&rows[0], start, end, &x[0], &code_child[0], n_children,
                        &offsets[0], &tmp[0])


def _test_n_chunks(Py_ssize_t start, Py_ssize_t end, Py_ssize_t chunk_size):
    return fc_n_chunks(start, end, chunk_size)


FC_CHUNK_SIZE = FC_CHUNK
