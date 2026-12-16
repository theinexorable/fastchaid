# Summary tables over a node's rows, and in-place regrouping of rows on split
# (design record, sections 7 and 9.3).
#
# Data layout (shared, read-only, by every tree of an ensemble):
#   x      predictor codes, one uint16 column per predictor (code_t *)
#   y      target: class codes 0..J-1 (int *) or values (double *)
#   f      frequency weights (double *), or NULL for all 1
#   cw     case weights (double *), or NULL when there are none
#   rows   row indexes (Py_ssize_t *); a node owns the segment [start, end)
#
# Determinism: a node's rows are processed in fixed chunks of FC_CHUNK rows,
# counted from the start of the node's segment; each chunk is summed on its
# own and the chunk results are added in chunk order. The result therefore
# does not depend on how chunks are spread over threads (section 7, limit 6).

ctypedef unsigned short code_t

cdef enum:
    FC_CHUNK = 16384

# Classification: n[k, j] += f, and (if w != NULL) w[k, j] += cw * f, over the
# rows of chunk number `chunk` of the segment, for one predictor column with
# K codes and J classes. n and w are zeroed first.
cdef void fc_count_chunk(const code_t *xcol, const int *y, const double *f,
                         const double *cw, const Py_ssize_t *rows,
                         Py_ssize_t start, Py_ssize_t end, Py_ssize_t chunk,
                         Py_ssize_t chunk_size, Py_ssize_t K, Py_ssize_t J,
                         double *n, double *w) noexcept nogil

# The whole segment: chunk by chunk, added in order; `tmp` has room for two
# K x J tables. w may be NULL (then cw is ignored).
cdef void fc_count_table(const code_t *xcol, const int *y, const double *f,
                         const double *cw, const Py_ssize_t *rows,
                         Py_ssize_t start, Py_ssize_t end, Py_ssize_t chunk_size,
                         Py_ssize_t K, Py_ssize_t J, double *n, double *w,
                         double *tmp) noexcept nogil

# Regression: per code k, W[k] = sum of cw f, mean[k], M2[k] = sum of
# cw f (y - mean)^2, N[k] = sum of f (two passes over the chunk).
cdef void fc_moment_chunk(const code_t *xcol, const double *y, const double *f,
                          const double *cw, const Py_ssize_t *rows,
                          Py_ssize_t start, Py_ssize_t end, Py_ssize_t chunk,
                          Py_ssize_t chunk_size, Py_ssize_t K, double *W,
                          double *mean, double *M2, double *N) noexcept nogil

# The whole segment: chunk results combined in order (Chan et al.); `tmp` has
# room for 4 K doubles.
cdef void fc_moment_table(const code_t *xcol, const double *y, const double *f,
                          const double *cw, const Py_ssize_t *rows,
                          Py_ssize_t start, Py_ssize_t end, Py_ssize_t chunk_size,
                          Py_ssize_t K, double *W, double *mean, double *M2,
                          double *N, double *tmp) noexcept nogil

# Number of chunks of a segment.
cdef Py_ssize_t fc_n_chunks(Py_ssize_t start, Py_ssize_t end, Py_ssize_t chunk_size) noexcept nogil

# Stable in-place regrouping of rows[start:end] by child = code_child[x[row]]:
# afterwards child c owns rows[offsets[c]:offsets[c + 1]], in the old order.
# `tmp` has room for end - start indexes. Returns -1 if a row's code has no
# child (code_child < 0), else 0.
cdef int fc_partition(Py_ssize_t *rows, Py_ssize_t start, Py_ssize_t end,
                      const code_t *xcol, const int *code_child, int n_children,
                      Py_ssize_t *offsets, Py_ssize_t *tmp) noexcept nogil
