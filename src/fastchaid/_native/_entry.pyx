# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
#
# The only Python-facing compiled module (design record, section 9.3): packed
# grow settings, growing a tree, routing rows through a tree. Inputs are
# checked here (codes within range, row numbers valid), so the compiled code
# behind it can trust them.

import cython
import numpy as np

from libc.math cimport isfinite
from libc.stdint cimport uint64_t
from libc.string cimport memcpy, memset

from ._distributions cimport FC_NOMINAL, FC_ORDINAL
from libc.stdlib cimport calloc, free, malloc

from ._grow cimport (
    FC_CANCELLED,
    FC_R_SPLIT,
    fc_better,
    fc_chunk_table_size,
    fc_chunk_tables,
    fc_eval_from_chunks,
    fc_eval_predictor,
    fc_merge_result,
    fc_node_best,
    fc_node_decide,
    fc_node_partition,
    fc_node_predictors,
    fc_node_prepare,
    fc_node_split,
    fc_scratch,
    fc_scratch_free,
    fc_scratch_init,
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
from ._predict cimport fc_apply, fc_jweights, fc_reroute
from ._random cimport fc_bootstrap_counts, fc_choose_subset, fc_rng, fc_rng_seed
from ._stats cimport FC_LIKELIHOOD, FC_PEARSON
from ._tables cimport FC_CHUNK, code_t, fc_n_chunks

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
                 Py_ssize_t chunk_size=FC_CHUNK, int node_k=0, seed=0, stream=0):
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
        if node_k < 0:
            raise ValueError("node_k must be >= 0")
        self.gs.node_k = node_k
        self.gs.seed = <uint64_t>(int(seed) & 0xFFFFFFFFFFFFFFFF)
        self.gs.stream = <uint64_t>(int(stream) & 0xFFFFFFFFFFFFFFFF)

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


cdef int _check_codes(const code_t[:, ::1] codes, const int[::1] n_codes,
                      Py_ssize_t start=0, Py_ssize_t end=-1) except -1:
    cdef Py_ssize_t P = codes.shape[0], n = end if end >= 0 else codes.shape[1], p, t
    cdef int bad = -1
    with nogil:
        for p in range(P):
            for t in range(start, n):
                if codes[p, t] >= n_codes[p]:
                    bad = <int>p
                    break
            if bad >= 0:
                break
    if bad >= 0:
        raise ValueError(f"predictor {bad}: a code is not below n_codes")
    return 0


ctypedef struct _pending:
    int reason             # prepare's reason (FC_R_SPLIT: may be split)
    int present
    int evaluated
    Py_ssize_t best_p
    fc_merge_result best
    int *group             # Kmax entries


cdef class Grower:
    """One tree being grown, with every step callable on its own so that
    ``_dispatch`` can run them on threads (design record, section 8).

    The arguments are those of :func:`grow_tree`. Methods that do the work
    release the GIL and may run at the same time on different nodes of the
    current level; ``begin_level``, ``begin_big``, ``finish_big`` and
    ``decide_level`` run in one thread between the parallel phases.
    """

    cdef fc_data d
    cdef fc_grow_settings gs
    cdef fc_tree t
    cdef Py_ssize_t *rows
    cdef code_t *zeros
    cdef int *cancel_ptr
    cdef Py_ssize_t Kmax
    cdef Py_ssize_t level_a, level_b
    cdef _pending *pend
    cdef int *pend_groups
    cdef fc_merge_result *big_res        # (level node, predictor) slots
    cdef int *big_groups
    cdef Py_ssize_t *big_node_slot       # node - level_a -> slot, -1
    cdef Py_ssize_t n_big
    cdef readonly object rows_array
    cdef readonly object cancel_flag
    cdef readonly Py_ssize_t n_used_predictors
    cdef object _keep
    cdef bint done

    def __cinit__(self):
        fc_tree_init(&self.t, 1)

    def __init__(self, const code_t[:, ::1] codes, const int[::1] n_codes,
                 const int[::1] kind, const int[::1] missing_code, y, f, cw, rows,
                 GrowSettings settings, use_predictor=None, cancel=None):
        cdef Py_ssize_t P = codes.shape[0], n = codes.shape[1], t, nr, vdim
        cdef const int[::1] yc
        cdef const double[::1] yv, fv, cv
        cdef const unsigned char[::1] up
        cdef Py_ssize_t[::1] rv
        cdef int[::1] cf
        cdef bint cont = settings.gs.ti.target_type == FC_T_CONTINUOUS
        keep = [settings]
        self.gs = settings.gs
        if n_codes.shape[0] != P or kind.shape[0] != P or missing_code.shape[0] != P:
            raise ValueError("n_codes, kind and missing_code need one entry per predictor")
        self.Kmax = 2
        for t in range(P):
            if n_codes[t] < 1 or n_codes[t] > 65536:
                raise ValueError("n_codes must be between 1 and 65536")
            if kind[t] != FC_NOMINAL and kind[t] != FC_ORDINAL:
                raise ValueError("kind must be 0 (nominal) or 1 (ordinal)")
            if missing_code[t] >= n_codes[t]:
                raise ValueError("missing_code must be below n_codes")
            if n_codes[t] > self.Kmax:
                self.Kmax = n_codes[t]
        _check_codes(codes, n_codes)
        keep += [codes, n_codes, kind, missing_code]
        memset(&self.d, 0, sizeof(fc_data))
        self.d.n_rows = n
        self.d.P = P
        self.d.x = &codes[0, 0] if P > 0 and n > 0 else NULL
        self.d.n_codes = &n_codes[0] if P > 0 else NULL
        self.d.kind = &kind[0] if P > 0 else NULL
        self.d.missing_code = &missing_code[0] if P > 0 else NULL
        if cont:
            yv = np.ascontiguousarray(y, dtype=np.float64)
            if yv.shape[0] != n:
                raise ValueError("y needs one value per row")
            self.d.yv = &yv[0] if n > 0 else NULL
            keep.append(yv)
            vdim = 4
        else:
            yc = np.ascontiguousarray(y, dtype=np.int32)
            if yc.shape[0] != n:
                raise ValueError("y needs one value per row")
            self.d.yc = &yc[0] if n > 0 else NULL
            keep.append(yc)
            vdim = 2 * self.gs.ti.J
        if f is not None:
            fv = np.ascontiguousarray(f, dtype=np.float64)
            if fv.shape[0] != n:
                raise ValueError("f needs one value per row")
            self.d.f = &fv[0] if n > 0 else NULL
            keep.append(fv)
        if cw is not None:
            cv = np.ascontiguousarray(cw, dtype=np.float64)
            if cv.shape[0] != n:
                raise ValueError("cw needs one value per row")
            self.d.cw = &cv[0] if n > 0 else NULL
            keep.append(cv)
        self.n_used_predictors = P
        if use_predictor is not None:
            up = np.ascontiguousarray(use_predictor, dtype=np.uint8)
            if up.shape[0] != P:
                raise ValueError("use_predictor needs one entry per predictor")
            self.gs.use_predictor = &up[0] if P > 0 else NULL
            keep.append(up)
            self.n_used_predictors = int(np.count_nonzero(np.asarray(up)))
        else:
            self.gs.use_predictor = NULL
        self.cancel_flag = (np.zeros(1, dtype=np.int32) if cancel is None
                            else np.asarray(cancel, dtype=np.int32))
        cf = self.cancel_flag
        self.cancel_ptr = &cf[0]

        self.rows_array = np.array(rows, dtype=np.intp, copy=True).reshape(-1)
        rv = self.rows_array
        nr = rv.shape[0]
        for t in range(nr):
            if rv[t] < 0 or rv[t] >= n:
                raise ValueError("rows must be row numbers of the data")
            if not cont and (yc[rv[t]] < 0 or yc[rv[t]] >= self.gs.ti.J):
                raise ValueError("class codes of the used rows must be in 0..n_classes-1")
            if cont and not isfinite(yv[rv[t]]):
                raise ValueError("target values of the used rows must be finite")
        self.rows = &rv[0] if nr > 0 else NULL
        self._keep = keep
        self.zeros = <code_t *>calloc(n if n > 0 else 1, sizeof(code_t))
        if self.zeros == NULL:
            raise MemoryError()
        fc_tree_free(&self.t)
        fc_tree_init(&self.t, vdim)
        if fc_tree_add_node(&self.t, -1, 0, 0, nr) < 0:
            raise MemoryError()
        self.level_a = 0
        self.level_b = 1

    def __dealloc__(self):
        self._free_level()
        fc_tree_free(&self.t)
        free(self.zeros)

    cdef void _free_level(self) noexcept:
        free(self.pend)
        free(self.pend_groups)
        free(self.big_res)
        free(self.big_groups)
        free(self.big_node_slot)
        self.pend = NULL
        self.pend_groups = NULL
        self.big_res = NULL
        self.big_groups = NULL
        self.big_node_slot = NULL
        self.n_big = 0

    cdef int _raise(self, int status) except -1:
        if status == FC_OK:
            return 0
        if status == FC_NO_MEMORY:
            raise MemoryError()
        if status == FC_CANCELLED:
            raise KeyboardInterrupt()
        raise RuntimeError(f"internal error in the tree grower ({status})")

    # -- facts
    @property
    def n_nodes(self):
        return self.t.n_nodes

    @property
    def level(self):
        """(first, end) node numbers of the level being grown."""
        return self.level_a, self.level_b

    def node_sizes(self, Py_ssize_t a, Py_ssize_t b):
        """Rows of nodes a..b-1."""
        out = np.empty(b - a, dtype=np.intp)
        cdef Py_ssize_t[::1] v = out
        cdef Py_ssize_t i
        for i in range(a, b):
            v[i - a] = self.t.row_end[i] - self.t.row_start[i]
        return out

    def n_chunks(self, Py_ssize_t node):
        return fc_n_chunks(self.t.row_start[node], self.t.row_end[node], self.gs.chunk_size)

    def node_predictors(self, Py_ssize_t node):
        """Predictors that may split `node` (with feature_scope="node", the
        node's random subset)."""
        mask = np.zeros(max(1, self.d.P), dtype=np.uint8)
        cdef unsigned char[::1] mv = mask
        if fc_node_predictors(&self.d, &self.gs, node, &mv[0]) < 0:
            raise MemoryError()
        return [p for p in range(self.d.P) if mv[p]]

    def used_predictors(self):
        return [p for p in range(self.d.P)
                if self.gs.use_predictor == NULL or self.gs.use_predictor[p] != 0]

    # -- the whole rest in one compiled call (the sequential path)
    def grow_rest(self):
        """Grows every node from the current level on, sequentially."""
        cdef int status
        cdef Py_ssize_t first = self.level_a
        self._free_level()
        with nogil:
            status = fc_grow(&self.d, &self.gs, self.rows, &self.t, first, self.cancel_ptr)
        self._raise(status)
        self.level_a = self.level_b = self.t.n_nodes
        self.done = True

    # -- one level, in phases
    def begin_level(self):
        """Prepares storage for the current level's nodes."""
        cdef Py_ssize_t m = self.level_b - self.level_a, i
        self._free_level()
        self.pend = <_pending *>calloc(m if m > 0 else 1, sizeof(_pending))
        self.pend_groups = <int *>malloc((m if m > 0 else 1) * self.Kmax * sizeof(int))
        self.big_node_slot = <Py_ssize_t *>malloc((m if m > 0 else 1) * sizeof(Py_ssize_t))
        if self.pend == NULL or self.pend_groups == NULL or self.big_node_slot == NULL:
            self._free_level()
            raise MemoryError()
        for i in range(m):
            self.pend[i].group = self.pend_groups + i * self.Kmax
            self.pend[i].best_p = -1
            self.big_node_slot[i] = -1

    cdef int _prepare(self, fc_scratch *s, Py_ssize_t node) noexcept nogil:
        cdef _pending *pd = &self.pend[node - self.level_a]
        pd.reason = fc_node_prepare(&self.d, &self.gs, s, self.zeros, self.rows, &self.t,
                                    node, &pd.present)
        return pd.reason

    cdef bint _worth_testing(self, Py_ssize_t node) noexcept nogil:
        # the max_nodes rule needs no tests; t.n_nodes only grows, so a node
        # skipped here would also be stopped by fc_node_decide
        cdef _pending *pd = &self.pend[node - self.level_a]
        return pd.reason == FC_R_SPLIT and not (
            self.gs.max_nodes > 0 and self.t.n_nodes + 2 > self.gs.max_nodes)

    def eval_nodes(self, Py_ssize_t a, Py_ssize_t b):
        """Prepares nodes a..b-1 of the level and finds each one's best split."""
        cdef fc_scratch s
        cdef int status = FC_OK
        cdef Py_ssize_t node
        cdef int *tmp
        cdef _pending *pd
        if not (self.level_a <= a <= b <= self.level_b):
            raise ValueError("nodes outside the current level")
        if fc_scratch_init(&s, self.Kmax, self.gs.ti.J) != FC_OK:
            raise MemoryError()
        tmp = <int *>malloc(self.Kmax * sizeof(int))
        if tmp == NULL:
            fc_scratch_free(&s)
            raise MemoryError()
        with nogil:
            for node in range(a, b):
                if self.cancel_ptr[0] != 0:
                    status = FC_CANCELLED
                    break
                pd = &self.pend[node - self.level_a]
                self._prepare(&s, node)
                if self._worth_testing(node):
                    status = fc_node_best(&self.d, &self.gs, &s, self.rows, &self.t, node,
                                          pd.present, &pd.best_p, &pd.best, pd.group, tmp,
                                          self.cancel_ptr)
                    if status != FC_OK:
                        break
                pd.evaluated = 1
        free(tmp)
        fc_scratch_free(&s)
        self._raise(status)

    # big nodes: prepare, then one task per predictor (or per row chunks)
    def prepare_node(self, Py_ssize_t node):
        """Summary and the rules without tests; True if the node needs its
        predictors tested."""
        cdef fc_scratch s
        cdef bint worth
        if not (self.level_a <= node < self.level_b):
            raise ValueError("node outside the current level")
        if fc_scratch_init(&s, 1, self.gs.ti.J) != FC_OK:
            raise MemoryError()
        with nogil:
            self._prepare(&s, node)
            worth = self._worth_testing(node)
        fc_scratch_free(&s)
        return worth

    def begin_big(self, nodes):
        """Result slots for the big nodes of the level (one per predictor)."""
        cdef Py_ssize_t k = 0, P = self.d.P
        nodes = list(nodes)
        free(self.big_res)
        free(self.big_groups)
        self.n_big = len(nodes)
        self.big_res = <fc_merge_result *>calloc(max(1, self.n_big * P), sizeof(fc_merge_result))
        self.big_groups = <int *>malloc(max(1, self.n_big * P * self.Kmax) * sizeof(int))
        if self.big_res == NULL or self.big_groups == NULL:
            raise MemoryError()
        for node in nodes:
            self.big_node_slot[<Py_ssize_t>node - self.level_a] = k
            k += 1

    cdef Py_ssize_t _slot(self, Py_ssize_t node, Py_ssize_t p) except -1:
        if not (self.level_a <= node < self.level_b) or not (0 <= p < self.d.P):
            raise ValueError("node or predictor out of range")
        k = self.big_node_slot[node - self.level_a]
        if k < 0:
            raise ValueError("not a big node of this level")
        return k * self.d.P + p

    def eval_predictor(self, Py_ssize_t node, Py_ssize_t p):
        """Tests predictor p at a big node (result kept for finish_big)."""
        cdef Py_ssize_t slot = self._slot(node, p)
        cdef fc_scratch s
        cdef int g, present = self.pend[node - self.level_a].present
        cdef bint cont = self.gs.ti.target_type == FC_T_CONTINUOUS
        if fc_scratch_init(&s, self.d.n_codes[p], self.gs.ti.J) != FC_OK:
            raise MemoryError()
        with nogil:
            if self.cancel_ptr[0] != 0:
                g = FC_CANCELLED
            else:
                g = fc_eval_predictor(&self.d, &self.gs, &s, p, self.rows,
                                      self.t.row_start[node], self.t.row_end[node],
                                      0 if cont else present,
                                      self.big_groups + slot * self.Kmax, &self.big_res[slot])
                if g >= 0 and g < 2:
                    self.big_res[slot].n_groups = g
        fc_scratch_free(&s)
        if g < 0:
            self._raise(g)

    def chunk_table_size(self, Py_ssize_t p):
        return fc_chunk_table_size(&self.gs, self.d.n_codes[p])

    def chunk_tables(self, Py_ssize_t node, Py_ssize_t p, Py_ssize_t c0, Py_ssize_t c1,
                     double[:, ::1] buf):
        """Tables of predictor p over row chunks c0..c1-1 of a node, one row of
        buf per chunk (chunk c in row c)."""
        cdef Py_ssize_t nc = fc_n_chunks(self.t.row_start[node], self.t.row_end[node],
                                         self.gs.chunk_size)
        self._slot(node, p)
        if not (0 <= c0 <= c1 <= nc) or buf.shape[0] < nc \
                or buf.shape[1] != fc_chunk_table_size(&self.gs, self.d.n_codes[p]):
            raise ValueError("bad chunk range or buffer")
        if c1 > c0:
            with nogil:
                if self.cancel_ptr[0] == 0:
                    fc_chunk_tables(&self.d, &self.gs, p, self.rows, self.t.row_start[node],
                                    self.t.row_end[node], c0, c1, &buf[c0, 0])
        if self.cancel_ptr[0] != 0:
            raise KeyboardInterrupt()

    def eval_from_chunks(self, Py_ssize_t node, Py_ssize_t p, const double[:, ::1] buf):
        """Adds the chunk tables in order and tests predictor p."""
        cdef Py_ssize_t slot = self._slot(node, p)
        cdef Py_ssize_t nc = fc_n_chunks(self.t.row_start[node], self.t.row_end[node],
                                         self.gs.chunk_size)
        cdef fc_scratch s
        cdef int g, present = self.pend[node - self.level_a].present
        cdef bint cont = self.gs.ti.target_type == FC_T_CONTINUOUS
        if buf.shape[0] < nc or buf.shape[1] != fc_chunk_table_size(&self.gs, self.d.n_codes[p]):
            raise ValueError("bad buffer")
        if fc_scratch_init(&s, self.d.n_codes[p], self.gs.ti.J) != FC_OK:
            raise MemoryError()
        with nogil:
            g = fc_eval_from_chunks(&self.d, &self.gs, &s, p, &buf[0, 0] if nc > 0 else NULL,
                                    nc, 0 if cont else present,
                                    self.big_groups + slot * self.Kmax, &self.big_res[slot])
            if g >= 0 and g < 2:
                self.big_res[slot].n_groups = g
        fc_scratch_free(&s)
        if g < 0:
            self._raise(g)

    def finish_big(self, Py_ssize_t node):
        """Picks the big node's best predictor from its slots."""
        cdef Py_ssize_t p, slot, k
        cdef _pending *pd
        if not (self.level_a <= node < self.level_b):
            raise ValueError("node outside the current level")
        pd = &self.pend[node - self.level_a]
        k = self.big_node_slot[node - self.level_a]
        if k < 0:
            raise ValueError("not a big node of this level")
        pd.best_p = -1
        mask = np.zeros(max(1, self.d.P), dtype=np.uint8)
        cdef unsigned char[::1] mv = mask
        if fc_node_predictors(&self.d, &self.gs, node, &mv[0]) < 0:
            raise MemoryError()
        if self._worth_testing(node):
            for p in range(self.d.P):
                if mv[p] == 0:
                    continue
                slot = k * self.d.P + p
                if self.big_res[slot].n_groups < 2:
                    continue
                if fc_better(&self.big_res[slot], p, &pd.best, pd.best_p):
                    pd.best_p = p
                    pd.best = self.big_res[slot]
                    memcpy(pd.group, self.big_groups + slot * self.Kmax,
                           self.d.n_codes[p] * sizeof(int))
        pd.evaluated = 1

    def decide_level(self):
        """Decides and records the splits of the level in node order; returns
        the nodes that split (their rows are regrouped by ``partition``)."""
        cdef Py_ssize_t node, i
        cdef int status = FC_OK
        cdef _pending *pd
        cdef int *mapbuf = <int *>malloc(self.Kmax * sizeof(int))
        if mapbuf == NULL:
            raise MemoryError()
        split = []
        for node in range(self.level_a, self.level_b):
            pd = &self.pend[node - self.level_a]
            if not pd.evaluated:
                free(mapbuf)
                raise RuntimeError(f"node {node} was not evaluated")
            if fc_node_decide(&self.gs, &self.t, node, pd.reason, pd.best_p,
                              &pd.best) == FC_R_SPLIT:
                status = fc_node_split(&self.d, &self.t, node, pd.best_p, pd.group, &pd.best,
                                       mapbuf)
                if status != FC_OK:
                    break
                split.append(node)
        free(mapbuf)
        self._raise(status)
        return split

    def partition(self, Py_ssize_t node):
        """Regroups a split node's rows by child."""
        cdef Py_ssize_t m, r
        cdef Py_ssize_t *offsets
        cdef Py_ssize_t *tmp
        cdef int status
        if not (self.level_a <= node < self.level_b) or self.t.feature[node] < 0:
            raise ValueError("not a split node of the current level")
        m = self.t.row_end[node] - self.t.row_start[node]
        r = self.t.n_children[node]
        offsets = <Py_ssize_t *>malloc((r + 1) * sizeof(Py_ssize_t))
        tmp = <Py_ssize_t *>malloc((m if m > 0 else 1) * sizeof(Py_ssize_t))
        if offsets == NULL or tmp == NULL:
            free(offsets)
            free(tmp)
            raise MemoryError()
        with nogil:
            status = fc_node_partition(&self.d, self.rows, &self.t, node, offsets, tmp)
        free(offsets)
        free(tmp)
        self._raise(status)

    def next_level(self):
        """Moves on to the children of this level; False when none are left."""
        self._free_level()
        self.level_a = self.level_b
        self.level_b = self.t.n_nodes
        self.done = self.level_a >= self.level_b
        return not self.done

    # -- result
    def result(self):
        """The tree's arrays (see grow_tree)."""
        cdef fc_tree *tree = &self.t
        cdef Py_ssize_t m = tree.n_nodes
        if not self.done:
            raise RuntimeError("the tree is not fully grown")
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
            "value": _copy_doubles(tree.value, m, tree.vdim),
            "split": _copy_doubles(tree.split, m, FC_NSPLIT),
            "map": _copy_ints(tree.map, tree.map_len),
            "rows": self.rows_array,
        }


def grow_tree(const code_t[:, ::1] codes, const int[::1] n_codes, const int[::1] kind,
              const int[::1] missing_code, y, f, cw, rows, GrowSettings settings,
              use_predictor=None, cancel=None):
    """Grows one tree in one compiled call (the sequential path).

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
        Growing stops (KeyboardInterrupt) when cancel[0] becomes nonzero.

    Returns
    -------
    dict of arrays, one entry per node (see _grow.pxd), plus ``rows``
    (the rows regrouped node by node) and ``map``.
    """
    g = Grower(codes, n_codes, kind, missing_code, y, f, cw, rows, settings,
               use_predictor, cancel)
    g.grow_rest()
    return g.result()


def bootstrap(seed, stream, const double[::1] f, Py_ssize_t draws, n_rows=None):
    """Bootstrap replicate as frequency weights: ``draws`` rows drawn with
    replacement, row i with probability f[i] / sum(f) (f[i] <= 0: never);
    with f=None, uniformly from n_rows rows."""
    cdef Py_ssize_t n = f.shape[0] if f is not None else int(n_rows)
    cdef fc_rng rng
    out = np.zeros(n, dtype=np.float64)
    cum = np.empty(max(n, 1), dtype=np.float64)
    cdef double[::1] ov = out, cv = cum
    if draws < 0:
        raise ValueError("draws must be >= 0")
    fc_rng_seed(&rng, <uint64_t>(int(seed) & 0xFFFFFFFFFFFFFFFF),
                <uint64_t>(int(stream) & 0xFFFFFFFFFFFFFFFF))
    if n > 0:
        with nogil:
            fc_bootstrap_counts(&rng, &f[0] if f is not None else NULL, n, draws,
                                &ov[0], &cv[0])
    return out


def choose_subset(seed, stream, int p, int k):
    """k distinct predictors of 0..p-1 (sorted), from the given stream."""
    cdef fc_rng rng
    if not (0 <= k <= p):
        raise ValueError("need 0 <= k <= p")
    out = np.zeros(max(k, 1), dtype=np.int32)
    tmp = np.zeros(max(p, 1), dtype=np.int32)
    cdef int[::1] ov = out, tv = tmp
    fc_rng_seed(&rng, <uint64_t>(int(seed) & 0xFFFFFFFFFFFFFFFF),
                <uint64_t>(int(stream) & 0xFFFFFFFFFFFFFFFF))
    if k > 0:
        fc_choose_subset(&rng, p, k, &ov[0], &tv[0])
    return out[:k]


def apply(const int[::1] feature, const Py_ssize_t[::1] first_child,
          const Py_ssize_t[::1] map_offset, const int[::1] map,
          const code_t[:, ::1] codes, const int[::1] n_codes,
          Py_ssize_t[::1] out=None, Py_ssize_t start=0, Py_ssize_t end=-1):
    """Node where each row of ``codes`` (P, n) stops, as an intp array (n,).

    The tree arrays are those returned by ``grow_tree``; ``n_codes`` must be
    the encoder's, so every code indexes inside its node's map. With ``out``,
    only rows start..end-1 are routed, into out[start:end] (threads may fill
    different ranges of one array)."""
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
    if end < 0:
        end = n
    if not (0 <= start <= end <= n):
        raise ValueError("bad row range")
    if out is None:
        result = np.empty(n, dtype=np.intp)
        out = result
    else:
        result = out
        if out.shape[0] != n:
            raise ValueError("out needs one entry per row")
    _check_codes(codes, n_codes, start, end)
    if end > start:
        with nogil:
            fc_apply(&feature[0], &first_child[0], &map_offset[0],
                     &map[0] if map.shape[0] > 0 else NULL,
                     &codes[0, 0], n, start, end, &out[0])
    return result


def reroute(const int[::1] feature, const Py_ssize_t[::1] first_child,
            const Py_ssize_t[::1] map_offset, const int[::1] map,
            const code_t[:, ::1] codes, const int[::1] n_codes,
            const Py_ssize_t[::1] rows, const Py_ssize_t[::1] start, int j, int k,
            bint check_codes=True):
    """Nodes where rows end when started at ``start`` (their topmost node
    splitting on predictor j) with predictor j's code replaced by k.
    check_codes=False skips the scan of ``codes`` when the caller has
    already checked them (the importance runs many calls on one matrix)."""
    cdef Py_ssize_t m = rows.shape[0], nn = feature.shape[0], n = codes.shape[1], i, p, c
    if start.shape[0] != m:
        raise ValueError("rows and start differ in length")
    if codes.shape[0] != n_codes.shape[0] or not (0 <= j < n_codes.shape[0]) \
            or not (0 <= k < n_codes[j]):
        raise ValueError("bad predictor or code")
    if first_child.shape[0] != nn or map_offset.shape[0] != nn:
        raise ValueError("tree arrays differ in length")
    for i in range(nn):
        p = feature[i]
        if p < 0:
            continue
        if p >= n_codes.shape[0] or map_offset[i] < 0 or map_offset[i] + n_codes[p] > map.shape[0]:
            raise ValueError("the tree does not fit the data")
        for c in range(n_codes[p]):
            if map[map_offset[i] + c] >= 0 and (first_child[i] <= i or
                                                first_child[i] + map[map_offset[i] + c] >= nn):
                raise ValueError("the tree arrays are not consistent")
    for i in range(m):
        if not (0 <= rows[i] < n) or not (0 <= start[i] < nn):
            raise ValueError("row or start node out of range")
    if check_codes:
        _check_codes(codes, n_codes)
    out = np.empty(m, dtype=np.intp)
    cdef Py_ssize_t[::1] ov = out
    if m > 0:
        with nogil:
            fc_reroute(&feature[0], &first_child[0], &map_offset[0],
                       &map[0] if map.shape[0] > 0 else NULL, &codes[0, 0], n,
                       &rows[0], &start[0], m, j, k, &ov[0])
    return out


def jweights(const int[::1] feature, const Py_ssize_t[::1] first_child,
             const int[::1] n_children, const Py_ssize_t[::1] map_offset,
             const int[::1] map, const code_t[:, ::1] codes, const int[::1] n_codes,
             const Py_ssize_t[::1] rows, const Py_ssize_t[::1] start, const double[::1] f,
             int j):
    """(w_end, w_jstop) per node for predictor j (see _predict.pxd); the
    tree and codes must already have been checked (by apply)."""
    cdef Py_ssize_t m = rows.shape[0], nn = feature.shape[0], n = codes.shape[1], i
    if start.shape[0] != m or f.shape[0] != m:
        raise ValueError("rows, start and f differ in length")
    if n_children.shape[0] != nn or first_child.shape[0] != nn or map_offset.shape[0] != nn:
        raise ValueError("tree arrays differ in length")
    for i in range(nn):
        if feature[i] >= 0 and (first_child[i] <= i or first_child[i] + n_children[i] > nn
                                or feature[i] >= codes.shape[0]):
            raise ValueError("the tree arrays are not consistent")
    for i in range(m):
        if not (0 <= rows[i] < n) or not (0 <= start[i] < nn):
            raise ValueError("row or start node out of range")
    w_end = np.zeros(nn, dtype=np.float64)
    w_jstop = np.zeros(nn, dtype=np.float64)
    stack = np.empty(nn + 1, dtype=np.intp)
    cdef double[::1] we = w_end, wj = w_jstop
    cdef Py_ssize_t[::1] st = stack
    if m > 0:
        with nogil:
            fc_jweights(&feature[0], &first_child[0], &n_children[0], &map_offset[0],
                        &map[0] if map.shape[0] > 0 else NULL, &codes[0, 0], n, &rows[0],
                        &start[0], &f[0], m, j, &we[0], &wj[0], &st[0])
    return w_end, w_jstop
