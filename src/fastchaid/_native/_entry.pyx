# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
#
# The only Python-facing compiled module (design record, section 9.3): packed
# grow settings, growing a tree, routing rows through a tree. Inputs are
# checked here (codes within range, row numbers valid), so the compiled code
# behind it can trust them.

import cython
import numpy as np

from libc.math cimport isfinite
from libc.string cimport memcpy, memset

from ._distributions cimport FC_NOMINAL, FC_ORDINAL
from ._grow cimport (
    FC_CANCELLED,
    FC_INTERNAL,
    FC_NO_MEMORY,
    FC_NSPLIT,
    FC_OK,
    fc_data,
    fc_grow,
    fc_grow_settings,
    fc_tree,
    fc_tree_add_node,
    fc_tree_free,
    fc_tree_init,
)
from ._merge cimport (
    FC_CHAID,
    FC_COMPAT_KASS,
    FC_COMPAT_SPSS,
    FC_EXHAUSTIVE,
    FC_T_CONTINUOUS,
    FC_T_NOMINAL,
    FC_T_ORDINAL,
)
from ._predict cimport fc_apply
from ._stats cimport FC_LIKELIHOOD, FC_PEARSON
from ._tables cimport FC_CHUNK, code_t

SPLIT_FIELDS = ("stat", "df", "df2", "logp", "adj_logp", "log_bonferroni",
                "ss_between", "ss_within", "n_categories")
LEAF_REASONS = ("split", "max_depth", "min_parent", "pure", "no_predictor",
                "not_significant", "max_nodes")


def build_info():
    """Return facts about how this compiled module was built.

    Returns
    -------
    dict
        ``cython_version``: the Cython version that generated the C code;
        ``compiled``: always True (the module is compiled, not interpreted).
    """
    return {
        "cython_version": cython.__version__,
        "compiled": cython.compiled,
    }


cdef class GrowSettings:
    """All settings of the tree grower, checked and packed once per fit.

    Thresholds are p-values; sizes are sums of frequency weights. ``max_depth``
    and ``max_nodes`` take None for "no limit"."""

    cdef fc_grow_settings gs
    cdef double[::1] _scores
    cdef readonly object target

    def __init__(self, *, str target="nominal", Py_ssize_t n_classes=2, str chi2="pearson",
                 scores=None, double eps=1e-3, int max_iter=100, str method="chaid",
                 str compat="kass", double alpha_merge=0.05, bint resplit=False,
                 double alpha_split_merge=0.049, double alpha_split=0.05,
                 double min_parent=100.0, double min_child=50.0, max_depth=5,
                 max_nodes=1000, int exact_split_limit=12,
                 Py_ssize_t chunk_size=FC_CHUNK):
        memset(&self.gs, 0, sizeof(fc_grow_settings))
        if target not in ("nominal", "ordinal", "continuous"):
            raise ValueError(f"unknown target type {target!r}")
        if chi2 not in ("pearson", "likelihood"):
            raise ValueError(f"unknown chi-square statistic {chi2!r}")
        if method not in ("chaid", "exhaustive"):
            raise ValueError(f"unknown method {method!r}")
        if compat not in ("kass", "spss"):
            raise ValueError(f"unknown compat {compat!r}")
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.target = target
        J = 1 if target == "continuous" else n_classes
        if J < 1:
            raise ValueError("n_classes must be at least 1")
        if scores is None:
            scores = [j + 1.0 for j in range(J)]
        self._scores = np.ascontiguousarray(scores, dtype=np.float64)
        if self._scores.shape[0] != J:
            raise ValueError("scores needs one value per class")
        self.gs.ti.target_type = {"nominal": FC_T_NOMINAL, "ordinal": FC_T_ORDINAL,
                                  "continuous": FC_T_CONTINUOUS}[target]
        self.gs.ti.J = J
        self.gs.ti.chi2_kind = FC_PEARSON if chi2 == "pearson" else FC_LIKELIHOOD
        self.gs.ti.scores = &self._scores[0]
        self.gs.ti.eps = eps
        self.gs.ti.max_iter = max_iter
        self.gs.ms.method = FC_EXHAUSTIVE if method == "exhaustive" else FC_CHAID
        self.gs.ms.compat = FC_COMPAT_SPSS if compat == "spss" else FC_COMPAT_KASS
        self.gs.ms.alpha_merge = alpha_merge
        self.gs.ms.resplit = resplit
        self.gs.ms.alpha_split_merge = alpha_split_merge
        self.gs.ms.min_child = min_child
        self.gs.ms.exact_split_limit = exact_split_limit
        self.gs.alpha_split = alpha_split
        self.gs.min_parent = min_parent
        self.gs.max_depth = -1 if max_depth is None else max_depth
        self.gs.max_nodes = 0 if max_nodes is None else max_nodes
        self.gs.chunk_size = chunk_size
        self.gs.use_predictor = NULL

    @property
    def n_classes(self):
        return self.gs.ti.J


cdef object _copy_ints(const int *p, Py_ssize_t n):
    out = np.empty(n, dtype=np.int32)
    cdef int[::1] v = out
    if n > 0:
        memcpy(&v[0], p, n * sizeof(int))
    return out


cdef object _copy_sizes(const Py_ssize_t *p, Py_ssize_t n):
    out = np.empty(n, dtype=np.intp)
    cdef Py_ssize_t[::1] v = out
    if n > 0:
        memcpy(&v[0], p, n * sizeof(Py_ssize_t))
    return out


cdef object _copy_doubles(const double *p, Py_ssize_t n, Py_ssize_t m):
    out = np.empty((n, m), dtype=np.float64)
    cdef double[:, ::1] v = out
    if n > 0 and m > 0:
        memcpy(&v[0, 0], p, n * m * sizeof(double))
    return out


cdef int _check_codes(const code_t[:, ::1] codes, const int[::1] n_codes) except -1:
    cdef Py_ssize_t P = codes.shape[0], n = codes.shape[1], p, t
    cdef int bad = -1
    with nogil:
        for p in range(P):
            for t in range(n):
                if codes[p, t] >= n_codes[p]:
                    bad = <int>p
                    break
            if bad >= 0:
                break
    if bad >= 0:
        raise ValueError(f"predictor {bad}: a code is not below n_codes")
    return 0


def grow_tree(const code_t[:, ::1] codes, const int[::1] n_codes, const int[::1] kind,
              const int[::1] missing_code, y, f, cw, rows, GrowSettings settings,
              use_predictor=None, int[::1] cancel=None):
    """Grows one tree.

    Parameters
    ----------
    codes : uint16 array (P, n)
        Predictor codes, predictor by predictor (from the encoder).
    n_codes, kind, missing_code : int32 arrays (P,)
        Codes per predictor (categories + missing + unseen), 0 nominal /
        1 ordinal, and the missing code.
    y : int32 class codes 0..J-1, or float64 values (continuous target).
    f, cw : float64 arrays (n,) or None
        Frequency and case weights.
    rows : int array
        Rows used (each once; with bagging, the rows with a positive weight).
    settings : GrowSettings
    use_predictor : uint8 array (P,) or None
        Predictors that may split (random subsets in ensembles).
    cancel : int32 array (1,) or None
        Growing stops when cancel[0] becomes nonzero.

    Returns
    -------
    dict of arrays, one entry per node (see _grow.pxd), plus ``rows``
    (the rows regrouped node by node) and ``map``.
    """
    cdef Py_ssize_t P = codes.shape[0], n = codes.shape[1], t, nr
    cdef fc_data d
    cdef fc_tree tree
    cdef fc_grow_settings gs = settings.gs
    cdef const int[::1] yc
    cdef const double[::1] yv, fv, cv
    cdef const unsigned char[::1] up
    cdef Py_ssize_t[::1] rv
    cdef int status, *cp = NULL
    cdef Py_ssize_t vdim
    cdef bint cont = gs.ti.target_type == FC_T_CONTINUOUS

    if n_codes.shape[0] != P or kind.shape[0] != P or missing_code.shape[0] != P:
        raise ValueError("n_codes, kind and missing_code need one entry per predictor")
    for t in range(P):
        if n_codes[t] < 1 or n_codes[t] > 65536:
            raise ValueError("n_codes must be between 1 and 65536")
        if kind[t] != FC_NOMINAL and kind[t] != FC_ORDINAL:
            raise ValueError("kind must be 0 (nominal) or 1 (ordinal)")
        if missing_code[t] >= n_codes[t]:
            raise ValueError("missing_code must be below n_codes")
    _check_codes(codes, n_codes)
    memset(&d, 0, sizeof(d))
    d.n_rows = n
    d.P = P
    d.x = &codes[0, 0] if P > 0 and n > 0 else NULL
    d.n_codes = &n_codes[0] if P > 0 else NULL
    d.kind = &kind[0] if P > 0 else NULL
    d.missing_code = &missing_code[0] if P > 0 else NULL
    if cont:
        yv = np.ascontiguousarray(y, dtype=np.float64)
        if yv.shape[0] != n:
            raise ValueError("y needs one value per row")
        d.yv = &yv[0] if n > 0 else NULL
        vdim = 4
    else:
        yc = np.ascontiguousarray(y, dtype=np.int32)
        if yc.shape[0] != n:
            raise ValueError("y needs one value per row")
        d.yc = &yc[0] if n > 0 else NULL
        vdim = 2 * gs.ti.J
    if f is not None:
        fv = np.ascontiguousarray(f, dtype=np.float64)
        if fv.shape[0] != n:
            raise ValueError("f needs one value per row")
        d.f = &fv[0] if n > 0 else NULL
    if cw is not None:
        cv = np.ascontiguousarray(cw, dtype=np.float64)
        if cv.shape[0] != n:
            raise ValueError("cw needs one value per row")
        d.cw = &cv[0] if n > 0 else NULL
    if use_predictor is not None:
        up = np.ascontiguousarray(use_predictor, dtype=np.uint8)
        if up.shape[0] != P:
            raise ValueError("use_predictor needs one entry per predictor")
        gs.use_predictor = &up[0] if P > 0 else NULL
    if cancel is not None:
        cp = &cancel[0]

    row_arr = np.array(rows, dtype=np.intp, copy=True).reshape(-1)
    rv = row_arr
    nr = rv.shape[0]
    for t in range(nr):
        if rv[t] < 0 or rv[t] >= n:
            raise ValueError("rows must be row numbers of the data")
        if not cont and (yc[rv[t]] < 0 or yc[rv[t]] >= gs.ti.J):
            raise ValueError("class codes of the used rows must be in 0..n_classes-1")
        if cont and not isfinite(yv[rv[t]]):
            raise ValueError("target values of the used rows must be finite")

    fc_tree_init(&tree, vdim)
    try:
        if fc_tree_add_node(&tree, -1, 0, 0, nr) < 0:
            raise MemoryError()
        with nogil:
            status = fc_grow(&d, &gs, &rv[0] if nr > 0 else NULL, &tree, 0, cp)
        if status == FC_NO_MEMORY:
            raise MemoryError()
        if status == FC_CANCELLED:
            raise KeyboardInterrupt()
        if status != FC_OK:
            raise RuntimeError(f"internal error in the tree grower ({status})")
        m = tree.n_nodes
        return {
            "parent": _copy_ints(tree.parent, m),
            "depth": _copy_ints(tree.depth, m),
            "feature": _copy_ints(tree.feature, m),
            "n_children": _copy_ints(tree.n_children, m),
            "reason": _copy_ints(tree.reason, m),
            "first_child": _copy_sizes(tree.first_child, m),
            "map_offset": _copy_sizes(tree.map_offset, m),
            "row_start": _copy_sizes(tree.row_start, m),
            "row_end": _copy_sizes(tree.row_end, m),
            "value": _copy_doubles(tree.value, m, vdim),
            "split": _copy_doubles(tree.split, m, FC_NSPLIT),
            "map": _copy_ints(tree.map, tree.map_len),
            "rows": row_arr,
        }
    finally:
        fc_tree_free(&tree)


def apply(const int[::1] feature, const Py_ssize_t[::1] first_child,
          const Py_ssize_t[::1] map_offset, const int[::1] map,
          const code_t[:, ::1] codes, const int[::1] n_codes):
    """Node where each row of ``codes`` (P, n) stops, as an intp array (n,).

    The tree arrays are those returned by ``grow_tree``; ``n_codes`` must be
    the encoder's, so every code indexes inside its node's map."""
    cdef Py_ssize_t n = codes.shape[1], m = feature.shape[0], i, p, k, c
    if m == 0:
        raise ValueError("the tree has no nodes")
    if first_child.shape[0] != m or map_offset.shape[0] != m:
        raise ValueError("tree arrays differ in length")
    if codes.shape[0] != n_codes.shape[0]:
        raise ValueError("codes and n_codes differ in the number of predictors")
    for i in range(m):
        p = feature[i]
        if p < 0:
            continue
        if (p >= n_codes.shape[0] or map_offset[i] < 0
                or map_offset[i] + n_codes[p] > map.shape[0]):
            raise ValueError("the tree does not fit the data")
        for k in range(n_codes[p]):
            c = map[map_offset[i] + k]
            if c >= 0 and (first_child[i] <= i or first_child[i] + c >= m):
                raise ValueError("the tree arrays are not consistent")
    _check_codes(codes, n_codes)
    out = np.empty(n, dtype=np.intp)
    cdef Py_ssize_t[::1] ov = out
    if n > 0:
        with nogil:
            fc_apply(&feature[0], &first_child[0], &map_offset[0],
                     &map[0] if map.shape[0] > 0 else NULL,
                     &codes[0, 0], n, 0, n, &ov[0])
    return out
