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
