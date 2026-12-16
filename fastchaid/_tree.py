"""The fitted tree as compact arrays, and its readable exports (design record,
section 9.2).

A tree is grown by the compiled grower (``_native/_grow.pyx``), which returns
one entry per node in breadth-first order; :class:`Tree` keeps those arrays
(not the training rows) and turns them into predictions per node and into
text, rules or a DataFrame. Node 0 is the root; the children of node i are
``first_child[i] .. first_child[i] + n_children[i] - 1``; a row with code k of
the split predictor goes to child ``map[map_offset[i] + k]``, or stops at node
i if that is -1 (a category met only at prediction time, or one without
training data at that node).
"""

import math

import numpy as np

from ._compat import HAS_PANDAS, pd

SPLIT_FIELDS = ("stat", "df", "df2", "logp", "adj_logp", "log_bonferroni",
                "ss_between", "ss_within", "n_categories")
LEAF_REASONS = ("split", "max_depth", "min_parent", "pure", "no_predictor",
                "not_significant", "max_nodes")
_ARRAYS = ("parent", "depth", "feature", "n_children", "reason", "first_child",
           "map_offset", "value", "split", "map")


class Tree:
    """One fitted CHAID tree.

    Parameters
    ----------
    arrays : dict
        The arrays returned by the compiled grower (extra entries such as the
        regrouped rows are ignored).
    target : {"nominal", "ordinal", "continuous"}
    n_classes : int
        Number of classes of a categorical target (1 for a continuous one).
    """

    def __init__(self, arrays, target, n_classes=1):
        for name in _ARRAYS:
            setattr(self, name, np.asarray(arrays[name]))
        self.target = target
        self.n_classes = 1 if target == "continuous" else int(n_classes)

    # -- size and shape
    @property
    def node_count(self):
        return len(self.feature)

    @property
    def n_leaves(self):
        return int((self.feature < 0).sum())

    @property
    def max_depth(self):
        return int(self.depth.max())

    @property
    def is_leaf(self):
        return self.feature < 0

    def children(self, i):
        return range(self.first_child[i], self.first_child[i] + self.n_children[i])

    def child_codes(self, i, c, n_codes):
        """Codes of node i's split predictor that go to its c-th child."""
        off = self.map_offset[i]
        m = self.map[off:off + n_codes]
        return np.flatnonzero(m == c)

    # -- values per node
    @property
    def n_node_samples(self):
        """Sum of frequency weights per node."""
        if self.target == "continuous":
            return self.value[:, 3].copy()
        return self.value[:, :self.n_classes].sum(axis=1)

    @property
    def class_counts(self):
        """Categorical target: frequency-weighted class counts per node."""
        return self.value[:, :self.n_classes]

    @property
    def proba(self):
        """Categorical target: class probabilities per node, from the case-
        and frequency-weighted counts."""
        w = self.value[:, self.n_classes:2 * self.n_classes]
        tot = w.sum(axis=1, keepdims=True)
        return np.divide(w, tot, out=np.zeros_like(w), where=tot > 0)

    @property
    def mean(self):
        """Continuous target: weighted mean per node."""
        return self.value[:, 1].copy()

    def node_prediction(self):
        """Predicted class code (most probable; ties to the lower class) or
        mean, per node."""
        if self.target == "continuous":
            return self.mean
        return np.argmax(self.proba, axis=1)

    def split_stat(self, name):
        return self.split[:, SPLIT_FIELDS.index(name)]

    # -- exports
    def conditions(self, columns):
        """Condition of each node (on its parent's split predictor), as text;
        the root's is ""."""
        out = [""] * self.node_count
        for i in np.flatnonzero(self.feature >= 0):
            col = columns[self.feature[i]]
            for c, child in enumerate(self.children(i)):
                out[child] = describe(col, self.child_codes(i, c, col.n_codes))
        return out

    def _value_text(self, i, classes):
        n = self.n_node_samples[i]
        if self.target == "continuous":
            return f"n={_num(n)}, mean={self.mean[i]:.4g}"
        k = int(np.argmax(self.proba[i]))
        label = classes[k] if classes is not None else k
        return f"n={_num(n)}, class={label} (p={self.proba[i, k]:.3f})"

    def to_text(self, columns, classes=None):
        """The tree as indented text, one line per node."""
        cond = self.conditions(columns)
        lines = []

        def walk(i, indent):
            head = "root" if i == 0 else cond[i]
            text = f"{'    ' * indent}{head}: node {i}, {self._value_text(i, classes)}"
            if self.feature[i] >= 0:
                p = math.exp(self.split_stat("adj_logp")[i])
                text += f"  -> split on {columns[self.feature[i]].name} (adj. p={p:.3g})"
            lines.append(text)
            for child in self.children(i):
                walk(child, indent + 1)

        walk(0, 0)
        return "\n".join(lines)

    def to_rules(self, columns, classes=None):
        """One rule per leaf: the conditions on the path, then the prediction."""
        cond = self.conditions(columns)
        rules = []
        for leaf in np.flatnonzero(self.feature < 0):
            path, i = [], leaf
            while i > 0:
                path.append(f"({cond[i]})" if " OR " in cond[i] else cond[i])
                i = self.parent[i]
            lhs = " AND ".join(reversed(path)) if path else "always"
            rules.append(f"IF {lhs} THEN {self._value_text(leaf, classes)} [node {leaf}]")
        return rules

    def to_frame(self, columns, classes=None):
        """One row per node (needs pandas)."""
        if not HAS_PANDAS:
            raise ImportError("to_frame needs pandas")
        data = {
            "node": np.arange(self.node_count),
            "parent": self.parent,
            "depth": self.depth,
            "condition": self.conditions(columns),
            "n": self.n_node_samples,
            "split_on": [columns[p].name if p >= 0 else None for p in self.feature],
            "adj_p": np.exp(self.split_stat("adj_logp")),
            "p": np.exp(self.split_stat("logp")),
            "statistic": self.split_stat("stat"),
            "df": self.split_stat("df"),
            "leaf_reason": [LEAF_REASONS[r] if r >= 0 else None for r in self.reason],
        }
        if self.target == "continuous":
            data["mean"] = self.mean
        else:
            names = list(classes) if classes is not None else list(range(self.n_classes))
            for k, name in enumerate(names):
                data[f"p({name})"] = self.proba[:, k]
            data["prediction"] = [names[k] for k in self.node_prediction()]
        return pd.DataFrame(data)

    # -- persistence
    def __getstate__(self):
        return self.__dict__.copy()

    def __setstate__(self, state):
        self.__dict__.update(state)


def _num(x):
    return f"{x:.0f}" if float(x).is_integer() else f"{x:.4g}"


def describe(col, codes):
    """Text of "the predictor's value is one of these codes" for one encoder
    column (an object with ``name``, ``type``, ``n_categories``, ``cuts`` and
    ``labels()``, as in _encode.ColumnEncoder)."""
    codes = [int(k) for k in codes]
    ncat = col.n_categories
    missing = ncat in codes
    values = [k for k in codes if k < ncat]
    parts = []
    if values:
        if col.type == "continuous":
            parts.extend(_intervals(col.name, values, col.cuts))
        else:
            labels = col.labels()
            chosen = [str(labels[k]) for k in values]
            if len(chosen) == 1:
                parts.append(f"{col.name} = {chosen[0]}")
            else:
                parts.append(f"{col.name} in {{{', '.join(chosen)}}}")
    if missing:
        parts.append(f"{col.name} is missing")
    return " OR ".join(parts) if len(parts) > 1 else (parts[0] if parts else "")


def _intervals(name, values, cuts):
    values = sorted(values)
    runs, start = [], values[0]
    for a, b in zip(values, values[1:] + [None]):
        if b != a + 1:
            runs.append((start, a))
            start = b
    last = len(cuts) - 1
    out = []
    for a, b in runs:
        low = None if a == 0 else cuts[a - 1]
        high = None if b == last else cuts[b]
        if low is None and high is None:
            out.append(f"{name} is not missing")
        elif low is None:
            out.append(f"{name} <= {high:g}")
        elif high is None:
            out.append(f"{name} > {low:g}")
        else:
            out.append(f"{low:g} < {name} <= {high:g}")
    return out
