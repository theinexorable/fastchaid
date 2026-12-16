# The compiled tree grower (design record, sections 2, 3b, 8 and 9.3): Kass
# (1980) step 4 (choice of the best predictor) and the SPSS stopping rules,
# growing nodes in breadth-first order, so node numbers are breadth-first
# numbers. The pieces are separate functions so that the parallel paths of
# build step 7 can run the same code on threads:
#   fc_node_summary    target summary of a node's rows
#   fc_eval_predictor  table + merging of one predictor at one node
#   fc_grow            the whole tree (or the rest of it) in one call
#
# The fitted tree, node by node (node 0 is the root):
#   parent, depth          tree structure; children are numbered consecutively:
#   first_child, n_children   first_child .. first_child + n_children - 1
#   feature                split predictor, -1 for a leaf
#   map_offset             start of the node's code -> child map in `map`
#                          (n_codes[feature] entries; -1 for a leaf)
#   map                    child (0 .. n_children - 1) of each code, or -1:
#                          a row with that code stops at this node
#   value                  vdim doubles per node: categorical target n[J]
#                          (sum of f) then w[J] (sum of case weight x f);
#                          continuous target W, mean, M2, N
#   split                  FC_NSPLIT doubles per node (see below), NaN for leaves
#   row_start, row_end     the node's segment of the regrouped row array

from ._merge cimport fc_category_data, fc_merge_result, fc_merge_settings, fc_target_info
from libc.stdint cimport uint64_t

from ._tables cimport code_t

cdef enum:
    # split statistics stored per node
    FC_S_STAT = 0          # X2, G2, H2 or F of the chosen grouping
    FC_S_DF = 1            # chi-square df, or F df1
    FC_S_DF2 = 2           # F df2
    FC_S_LOGP = 3          # log unadjusted p
    FC_S_ADJ_LOGP = 4      # log Bonferroni-adjusted p
    FC_S_LOG_BONF = 5      # log Bonferroni multiplier
    FC_S_SSB = 6           # continuous target: between-groups sum of squares
    FC_S_SSW = 7           #   within-groups sum of squares
    FC_S_NCAT = 8          # categories with data (c of the multiplier)
    FC_NSPLIT = 9
    # leaf reasons (why a node was not split)
    FC_R_SPLIT = 0
    FC_R_DEPTH = 1
    FC_R_MIN_PARENT = 2
    FC_R_PURE = 3
    FC_R_NO_PREDICTOR = 4  # no predictor gives two groups
    FC_R_NOT_SIGNIFICANT = 5
    FC_R_MAX_NODES = 6
    # status codes
    FC_OK = 0
    FC_NO_MEMORY = -1
    FC_CANCELLED = -2
    FC_INTERNAL = -3

ctypedef struct fc_data:
    Py_ssize_t n_rows      # rows of the data arrays (not only the used ones)
    Py_ssize_t P           # predictors
    const code_t *x        # P x n_rows codes, predictor by predictor
    const int *n_codes     # codes per predictor (categories + missing + unseen)
    const int *kind        # FC_NOMINAL or FC_ORDINAL
    const int *missing_code
    const int *yc          # categorical target: class codes 0..J-1
    const double *yv       # continuous target values
    const double *f        # frequency weights, or NULL for all 1
    const double *cw       # case weights, or NULL

ctypedef struct fc_grow_settings:
    fc_target_info ti
    fc_merge_settings ms
    double alpha_split     # Kass step 4, on the adjusted p-value
    double min_parent      # smallest node (sum of f) that may be split
    int max_depth          # < 0: no limit
    Py_ssize_t max_nodes   # <= 0: no limit
    Py_ssize_t chunk_size  # rows per table chunk (FC_CHUNK)
    const unsigned char *use_predictor   # P flags, or NULL for all
    int node_k             # > 0: a random subset of node_k of the allowed
                           # predictors at every node (feature_scope="node")
    uint64_t seed          # random stream of node n: (seed, stream + n)
    uint64_t stream

# Per-thread scratch memory.
ctypedef struct fc_scratch:
    Py_ssize_t Kmax
    Py_ssize_t J
    double *n
    double *w
    double *tmp
    double *W
    double *mean
    double *M2
    double *N
    int *group_of

ctypedef struct fc_split:
    int feature            # -1: no split found
    int n_groups
    Py_ssize_t K
    int *group_of          # K entries (owned by the caller)
    fc_merge_result res

ctypedef struct fc_tree:
    Py_ssize_t n_nodes
    Py_ssize_t cap
    Py_ssize_t vdim
    int *parent
    int *depth
    int *feature
    int *n_children
    int *reason
    Py_ssize_t *first_child
    Py_ssize_t *map_offset
    Py_ssize_t *row_start
    Py_ssize_t *row_end
    double *value
    double *split
    int *map
    Py_ssize_t map_len
    Py_ssize_t map_cap

cdef int fc_scratch_init(fc_scratch *s, Py_ssize_t Kmax, Py_ssize_t J) noexcept nogil
cdef void fc_scratch_free(fc_scratch *s) noexcept nogil

cdef int fc_tree_init(fc_tree *t, Py_ssize_t vdim) noexcept nogil
cdef void fc_tree_free(fc_tree *t) noexcept nogil
# Appends a node (a leaf, not yet grown); returns its number or FC_NO_MEMORY.
cdef Py_ssize_t fc_tree_add_node(fc_tree *t, int parent, int depth, Py_ssize_t start,
                                 Py_ssize_t end) noexcept nogil

# Target summary of rows[start:end] into `value` (vdim doubles); `zeros` is an
# all-zero code column of n_rows entries.
cdef void fc_node_summary(const fc_data *d, const fc_grow_settings *gs, fc_scratch *s,
                          const code_t *zeros, const Py_ssize_t *rows,
                          Py_ssize_t start, Py_ssize_t end, double *value) noexcept nogil

# Builds predictor p's table over rows[start:end] and merges its categories.
# Returns the number of groups (0 or 1: p cannot split), or FC_NO_MEMORY.
# group_of receives n_codes[p] entries.
cdef int fc_eval_predictor(const fc_data *d, const fc_grow_settings *gs, fc_scratch *s,
                           Py_ssize_t p, const Py_ssize_t *rows, Py_ssize_t start,
                           Py_ssize_t end, int df_cols, int *group_of,
                           fc_merge_result *res) noexcept nogil

# The code -> child map of a split (design record, section 4a): codes with data
# go to their group; an ordinal category without data at the node goes to the
# group of its neighbours if they agree, else to its lower neighbour's group;
# every other code without data (nominal categories, the missing code, the
# unseen code) maps to -1.
cdef void fc_split_map(const fc_data *d, Py_ssize_t p, const int *group_of,
                       int *out) noexcept nogil

# --- The steps of one node, shared by fc_grow and the parallel paths (step 7).
# A node is grown in four steps: prepare (summary and the stopping rules that
# need no tests), choose the best predictor (Kass step 4), decide (threshold
# and max_nodes, in node order), split (map and children) and partition (rows
# regrouped, children's segments). Within one level, prepare, choose and
# partition may run in parallel; decide and split run in node order.

# Writes the node's summary; returns FC_R_SPLIT if the node may be split,
# else the reason it may not. *present: classes present (continuous: 2 if the
# target varies, else 1).
cdef int fc_node_prepare(const fc_data *d, const fc_grow_settings *gs, fc_scratch *s,
                         const code_t *zeros, const Py_ssize_t *rows, fc_tree *t,
                         Py_ssize_t node, int *present) noexcept nogil

# Predictors that may split `node`: use_predictor, and with node_k > 0 a
# random subset of them drawn from the node's own stream. mask gets P flags;
# returns how many are set, or FC_NO_MEMORY.
cdef int fc_node_predictors(const fc_data *d, const fc_grow_settings *gs, Py_ssize_t node,
                            unsigned char *mask) noexcept nogil

# True if result a (predictor pa) beats b (predictor pb; pb < 0: no result):
# smaller adjusted p, then smaller unadjusted p, then lower predictor.
cdef bint fc_better(const fc_merge_result *a, Py_ssize_t pa, const fc_merge_result *b,
                    Py_ssize_t pb) noexcept nogil

# Evaluates every allowed predictor; *best_p = -1 if none gives two groups.
cdef int fc_node_best(const fc_data *d, const fc_grow_settings *gs, fc_scratch *s,
                      const Py_ssize_t *rows, const fc_tree *t, Py_ssize_t node, int present,
                      Py_ssize_t *best_p, fc_merge_result *best, int *best_group,
                      int *group_tmp, const int *cancel) noexcept nogil

# The final reason of a node (stored in t.reason): the prepare reason, else
# max_nodes, no predictor, not significant, or max_nodes for its groups.
cdef int fc_node_decide(const fc_grow_settings *gs, fc_tree *t, Py_ssize_t node,
                        int reason, Py_ssize_t best_p,
                        const fc_merge_result *best) noexcept nogil

# Records the split and appends the children (segments filled by partition).
cdef int fc_node_split(const fc_data *d, fc_tree *t, Py_ssize_t node, Py_ssize_t best_p,
                       const int *best_group, const fc_merge_result *best,
                       int *mapbuf) noexcept nogil

# Regroups the node's rows by child and sets the children's segments; offsets
# has room for n_children + 1 entries, tmp for the node's rows.
cdef int fc_node_partition(const fc_data *d, Py_ssize_t *rows, fc_tree *t,
                           Py_ssize_t node, Py_ssize_t *offsets,
                           Py_ssize_t *tmp) noexcept nogil

# --- Big nodes split into row chunks (section 7, limit 1). Each chunk's table
# is built on its own (fc_chunk_tables, in parallel); fc_eval_from_chunks adds
# them in chunk order, which gives exactly the table fc_eval_predictor builds.
cdef Py_ssize_t fc_chunk_table_size(const fc_grow_settings *gs, Py_ssize_t K) noexcept nogil
cdef void fc_chunk_tables(const fc_data *d, const fc_grow_settings *gs, Py_ssize_t p,
                          const Py_ssize_t *rows, Py_ssize_t start, Py_ssize_t end,
                          Py_ssize_t c0, Py_ssize_t c1, double *buf) noexcept nogil
cdef int fc_eval_from_chunks(const fc_data *d, const fc_grow_settings *gs, fc_scratch *s,
                             Py_ssize_t p, const double *buf, Py_ssize_t nc, int df_cols,
                             int *group_of, fc_merge_result *res) noexcept nogil

# Grows nodes first_node.. of t (rows regrouped in place) until no node is
# left; t must already hold first_node with its row segment. cancel may be
# NULL; growing stops with FC_CANCELLED when *cancel becomes nonzero.
cdef int fc_grow(const fc_data *d, const fc_grow_settings *gs, Py_ssize_t *rows,
                 fc_tree *t, Py_ssize_t first_node, const int *cancel) noexcept nogil
