# Routing rows through a fitted tree (design record, section 9.3).

from ._tables cimport code_t

# For rows t = 0..n-1 of x (P x n codes, predictor by predictor), out[t] = the
# node where the row stops: a leaf, or the node whose map sends the row's code
# to -1 (a category met only at prediction time, or one without training data
# at that node).
cdef void fc_apply(const int *feature, const Py_ssize_t *first_child,
                   const Py_ssize_t *map_offset, const int *map,
                   const code_t *x, Py_ssize_t n, Py_ssize_t start, Py_ssize_t end,
                   Py_ssize_t *out) noexcept nogil

# Re-routing for the exact variance-based importance (design record, section
# 11.2): rows[i] starts at node start[i] (its topmost node splitting on
# predictor j) and is routed with its code of predictor j replaced by k;
# out[i] = the node where it stops.
cdef void fc_reroute(const int *feature, const Py_ssize_t *first_child,
                     const Py_ssize_t *map_offset, const int *map,
                     const code_t *x, Py_ssize_t n, const Py_ssize_t *rows,
                     const Py_ssize_t *start, Py_ssize_t m, int j, int k,
                     Py_ssize_t *out) noexcept nogil

# Weights for the exact importance, all codes of predictor j at once: row
# rows[i] (weight f[i]) starts at start[i] and follows its own codes, except at
# nodes splitting on j, where it goes on to every child and also counts as
# stopping there. w_end[v] += f where it ends at v for any other reason (a
# leaf, or a code without a child); w_jstop[v] += f at every node v splitting
# on j that it reaches. stack has room for one entry per node. Returns -1 if
# a start node is out of range.
cdef int fc_jweights(const int *feature, const Py_ssize_t *first_child, const int *n_children,
                     const Py_ssize_t *map_offset, const int *map, const code_t *x,
                     Py_ssize_t n, const Py_ssize_t *rows, const Py_ssize_t *start,
                     const double *f, Py_ssize_t m, int j, double *w_end, double *w_jstop,
                     Py_ssize_t *stack) noexcept nogil
