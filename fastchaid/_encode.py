"""Input -> compact codes (design record, sections 4a and 9.2).

Every predictor becomes a column of uint16 codes:

* nominal and ordinal predictors: one code per category, in category order;
* continuous predictors: binned into at most ``max_bins`` ordered bins with the
  SPSS Modeler binning rule (Algorithms Guide, "Binning of Scale-Level
  Predictors"), using frequency weights;
* then two more codes: ``missing_code`` (= number of categories) for missing
  values, and ``unseen_code`` (= missing_code + 1) for categories met only at
  prediction time.

Continuous predictors become ordinal after binning; the missing code of an
ordinal predictor is Kass's floating category. pandas is optional: without it,
numpy arrays (numeric, string or object) work through the same code path.
"""

import numbers

import numpy as np

from ._compat import HAS_PANDAS, is_dataframe, is_series, pd

NOMINAL, ORDINAL, CONTINUOUS = "nominal", "ordinal", "continuous"
PREDICTOR_TYPES = (NOMINAL, ORDINAL, CONTINUOUS)
KIND_NOMINAL, KIND_ORDINAL = 0, 1          # as FC_NOMINAL / FC_ORDINAL in C
MAX_CATEGORIES = 65533                      # uint16 codes, two kept for missing / unseen


# ---------------------------------------------------------------------------
# Columns and missing values


def columns_of(X):
    """(names, columns, n_rows, from_dataframe) of a 2-D input."""
    if is_dataframe(X):
        if not X.columns.is_unique:
            repeated = list(X.columns[X.columns.duplicated()].unique())
            raise ValueError("X has duplicated column names, which must be unique: "
                             + _listed(repeated))
        names = [str(c) for c in X.columns]
        cols = [X.iloc[:, j] for j in range(X.shape[1])]
        return names, cols, X.shape[0], True
    if is_series(X):
        raise ValueError("X must be 2-dimensional; use X.to_frame() for a single column")
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-dimensional X, got {arr.ndim} dimension(s). Reshape your "
                         "data either using array.reshape(-1, 1) if your data has a single "
                         "feature or array.reshape(1, -1) if it contains a single sample.")
    names = [f"x{j}" for j in range(arr.shape[1])]
    return names, [arr[:, j] for j in range(arr.shape[1])], arr.shape[0], False


def _listed(names, limit=10):
    """The first names as text, for error messages."""
    text = ", ".join(repr(c) for c in names[:limit])
    return text if len(names) <= limit else f"{text}, ... ({len(names)} in total)"


def column_order(fitted, labels):
    """Position in ``labels`` of every fitted column label. Labels may be of
    any type (text, numbers, dates, tuples, ...) and are compared as pandas
    compares them. The order may differ from the one in fit; missing or
    additional labels are an error."""
    old, new = pd.Index(fitted), pd.Index(labels)
    order = new.get_indexer(old)
    missing = list(old[order < 0])
    extra = list(new[old.get_indexer(new) < 0])
    if missing or extra:
        message = "The feature names should match those that were passed during fit."
        if missing:
            message += f" Missing: {_listed(missing)}."
        if extra:
            message += f" Not seen in fit: {_listed(extra)}."
        raise ValueError(message)
    return order


def _is_missing_scalar(v):
    if v is None:
        return True
    if HAS_PANDAS and v is pd.NA:
        return True
    if isinstance(v, float) and v != v:
        return True
    if isinstance(v, np.floating) and np.isnan(v):
        return True
    return False


def _float_or_nan(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def isna(col):
    """Boolean mask of missing values (None, NaN, pd.NA, NaT)."""
    if is_series(col):
        return col.isna().to_numpy(dtype=bool)
    col = np.asarray(col)
    if col.dtype.kind == "f":
        return np.isnan(col)
    if col.dtype.kind == "O":
        if HAS_PANDAS:
            return np.asarray(pd.isna(col), dtype=bool)
        return np.fromiter((_is_missing_scalar(v) for v in col), dtype=bool, count=len(col))
    if col.dtype.kind in "mM":
        return np.isnat(col)
    return np.zeros(len(col), dtype=bool)


def _object_values(col):
    """Non-pandas view of a column's values as a numpy array."""
    if is_series(col):
        dtype = col.dtype
        if HAS_PANDAS and pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
            return col.to_numpy(dtype=float, na_value=np.nan)
        return col.to_numpy(dtype=object)
    return np.asarray(col)


def _is_number(v):
    return isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))


def default_type(col):
    """Predictor type when the user gives none."""
    if is_series(col):
        dtype = col.dtype
        if isinstance(dtype, pd.CategoricalDtype):
            return ORDINAL if dtype.ordered else NOMINAL
        if pd.api.types.is_bool_dtype(dtype):
            return NOMINAL
        if pd.api.types.is_datetime64_any_dtype(dtype) or pd.api.types.is_timedelta64_dtype(dtype):
            raise TypeError(f"column {col.name!r}: date and time columns are not supported; "
                            "convert them to numbers or categories first")
        if pd.api.types.is_numeric_dtype(dtype):
            return CONTINUOUS
        values = col.to_numpy(dtype=object)
    else:
        values = np.asarray(col)
        kind = values.dtype.kind
        if kind in "iuf":
            return CONTINUOUS
        if kind == "b":
            return NOMINAL
        if kind in "mM":
            raise TypeError("date and time columns are not supported; convert them first")
        if kind in "US":
            return NOMINAL
    if HAS_PANDAS:
        inferred = pd.api.types.infer_dtype(values, skipna=True)
        return CONTINUOUS if inferred in ("integer", "floating", "mixed-integer-float",
                                          "decimal") else NOMINAL
    present = [v for v in values if not _is_missing_scalar(v)]
    if present and all(_is_number(v) for v in present):
        return CONTINUOUS
    return NOMINAL


# ---------------------------------------------------------------------------
# Binning of continuous predictors (SPSS rule)


def spss_bin_cuts(values, weights, max_bins=10):
    """Upper cut points of the SPSS Modeler binning rule.

    For each distinct value y_i (ascending) with total weight w_i and
    cumulative weight cf_{i-1} of the smaller values,
    g = cf_{i-1} + (w_i + 1) / 2 if w_i >= 1 else cf_{i-1} + w_i / 2, and the
    bin index is floor(g / (W + 1) * max_bins), W = total weight. A value whose
    bin index differs from the previous value's starts a new bin; the bin's cut
    point is its largest value.
    """
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if values.size == 0:
        return np.empty(0)
    if np.all(weights == 1.0):            # the common case: one sort, no gather
        v = np.sort(values)
        w = np.ones(len(v))
    else:                                 # equal values' weights are summed: any order
        order = np.argsort(values)
        v, w = values[order], weights[order]
    start = np.flatnonzero(np.concatenate([[True], v[1:] != v[:-1]]))
    uniq = v[start]
    wu = np.add.reduceat(w, start)
    total = wu.sum()
    cf_prev = np.concatenate([[0.0], np.cumsum(wu)[:-1]])
    g = np.where(wu >= 1.0, cf_prev + (wu + 1.0) / 2.0, cf_prev + wu / 2.0)
    index = np.floor(g / (total + 1.0) * max_bins).astype(np.int64)
    cuts = []
    previous = None
    for value, b in zip(uniq, index):
        if b != previous:
            cuts.append(value)
            previous = b
        else:
            cuts[-1] = value
    return np.asarray(cuts, dtype=float)


# ---------------------------------------------------------------------------
# One column


class ColumnEncoder:
    """Codes of one predictor; fitted on the training rows."""

    # Ordinal categories that are numbers in increasing order (not the declared
    # order of a pandas categorical): new numbers are placed by their order.
    # False in models saved by version 0.1.0.
    _by_value = False

    def __init__(self, name, ptype):
        if ptype not in PREDICTOR_TYPES:
            raise ValueError(f"predictor {name!r}: type must be one of {PREDICTOR_TYPES}, got {ptype!r}")
        self.name = name
        self.type = ptype
        self.categories = None     # nominal / ordinal: category values in code order
        self.cuts = None           # continuous: upper cut points of the bins
        self._lookup = None
        self._numeric = False

    # -- properties of the codes
    @property
    def kind(self):
        return KIND_NOMINAL if self.type == NOMINAL else KIND_ORDINAL

    @property
    def n_categories(self):
        return len(self.cuts) if self.type == CONTINUOUS else len(self.categories)

    @property
    def missing_code(self):
        return self.n_categories

    @property
    def unseen_code(self):
        return self.n_categories + 1

    @property
    def n_codes(self):
        return self.n_categories + 2

    def labels(self):
        """Readable label of each category code (bins as intervals)."""
        if self.type == CONTINUOUS:
            out, low = [], None
            for c in self.cuts:
                out.append(f"<= {c:g}" if low is None else f"({low:g}, {c:g}]")
                low = c
            if out:
                out[-1] = f"> {self.cuts[-2]:g}" if len(self.cuts) > 1 else "all"
            return out
        return list(self.categories)

    # -- fitting
    def fit(self, col, missing, freq, max_bins):
        present = ~missing
        if self.type == CONTINUOUS:
            values = self._as_float(col, present)
            self.cuts = spss_bin_cuts(values, freq[present], max_bins)
            return self
        if is_series(col) and isinstance(col.dtype, pd.CategoricalDtype):
            cats = list(col.cat.categories)
        elif is_series(col):
            # hash-based distinct values first (fast), then sort the few left
            cats = self._sorted_unique(np.asarray(col[present].unique(), dtype=object))
        else:
            values = _object_values(col)[present]
            if values.dtype == object and HAS_PANDAS:
                values = np.asarray(pd.unique(values), dtype=object)
            cats = self._sorted_unique(values)
        if len(cats) > MAX_CATEGORIES:
            raise ValueError(f"predictor {self.name!r} has {len(cats)} categories; "
                             f"at most {MAX_CATEGORIES} are supported")
        self.categories = np.asarray(cats, dtype=object)
        self._build_lookup()
        declared = is_series(col) and isinstance(col.dtype, pd.CategoricalDtype)
        self._by_value = self.type == ORDINAL and self._numeric and not declared
        return self

    def _as_float(self, col, present):
        values = _object_values(col)[present]
        try:
            return np.asarray(values, dtype=float)
        except (TypeError, ValueError):
            raise TypeError(f"predictor {self.name!r} is continuous but has non-numeric values") from None

    @staticmethod
    def _sorted_unique(values):
        try:
            return list(np.unique(values))
        except TypeError:          # mixed types: a deterministic order anyway
            seen = {}
            for v in values:
                seen.setdefault(v, None)
            return sorted(seen, key=lambda v: (type(v).__name__, repr(v)))

    def _build_lookup(self):
        cats = list(self.categories)
        self._numeric = bool(cats) and all(_is_number(c) for c in cats)
        if self._numeric:
            arr = np.asarray(cats, dtype=float)
            order = np.argsort(arr, kind="stable")
            self._lookup = (arr[order], order.astype(np.int64))
        else:
            self._lookup = {c: i for i, c in enumerate(cats)}

    def __setstate__(self, state):
        self.__dict__.update(state)

    # -- codes
    def transform(self, col, missing=None):
        if missing is None:
            missing = isna(col)
        n = len(missing)
        codes = np.empty(n, dtype=np.uint16)
        present = ~missing
        if self.type == CONTINUOUS:
            values = self._as_float(col, present)
            if len(self.cuts):
                idx = np.searchsorted(self.cuts, values, side="left")
                np.minimum(idx, len(self.cuts) - 1, out=idx)
            else:
                idx = np.full(values.shape, self.unseen_code)
            codes[present] = idx
        elif is_series(col) and isinstance(col.dtype, pd.CategoricalDtype) and \
                list(col.cat.categories) == list(self.categories):
            codes[present] = col.cat.codes.to_numpy()[present]
        else:
            codes[present] = self._map(_object_values(col)[present])
        codes[missing] = self.missing_code
        return codes

    def _map(self, values):
        if self._numeric:
            sorted_cats, order = self._lookup
            try:
                vals = np.asarray(values, dtype=float)
            except (TypeError, ValueError):
                vals = None
                if self._by_value:       # some values are not numbers: one by one
                    vals = np.fromiter((_float_or_nan(v) for v in values), dtype=float,
                                       count=len(values))
            if vals is not None and self._by_value:
                # a new number takes the code of its lower neighbour (below the
                # lowest category: of the lowest), as the trees do for a
                # category without data at a node
                pos = np.searchsorted(sorted_cats, vals, side="right") - 1
                return np.where(np.isnan(vals), self.unseen_code, order[np.maximum(pos, 0)])
            if vals is not None:
                pos = np.searchsorted(sorted_cats, vals)
                pos_c = np.minimum(pos, len(sorted_cats) - 1)
                hit = (pos < len(sorted_cats)) & (sorted_cats[pos_c] == vals)
                return np.where(hit, order[pos_c], self.unseen_code)
        if HAS_PANDAS and not self._numeric:
            try:
                pos = pd.Index(self.categories).get_indexer(values)
                return np.where(pos < 0, self.unseen_code, pos)
            except (TypeError, ValueError):
                pass
        lookup = self._lookup if isinstance(self._lookup, dict) else {c: i for i, c in enumerate(self.categories)}
        unseen = self.unseen_code
        return np.fromiter((lookup.get(v, unseen) for v in values), dtype=np.int64, count=len(values))


# ---------------------------------------------------------------------------
# All predictors


class Encoder:
    """Codes of all predictors, fitted once and reused by ``predict``."""

    # DataFrame.columns as passed to fit, whatever the labels are; None after
    # fitting on an array, and in models saved by version 0.1.0
    column_labels = None
    # per predictor: which codes had training data; None in models saved by 0.1.0
    seen = None

    def fit(self, X, predictor_types=None, freq=None, max_bins=10, row_mask=None):
        names, cols, n, from_df = columns_of(X)
        if n == 0 or not cols:
            raise ValueError("X has no rows or no columns")
        self.feature_names = names
        self.from_dataframe = from_df
        self.column_labels = list(X.columns) if from_df else None
        types = _resolve_types(names, cols, predictor_types)
        freq = np.ones(n) if freq is None else np.asarray(freq, dtype=float)
        mask = np.ones(n, dtype=bool) if row_mask is None else row_mask
        self.columns = []
        for name, col, ptype in zip(names, cols, types):
            missing = isna(col)
            enc = ColumnEncoder(name, ptype)
            enc.fit(_take(col, mask), missing[mask], freq[mask], max_bins)
            self.columns.append(enc)
        return self

    @property
    def n_features(self):
        return len(self.columns)

    def missing_matrix(self, X):
        names, cols, n, _ = columns_of(X)
        return np.column_stack([isna(c) for c in cols]) if cols else np.zeros((n, 0), bool)

    def transform(self, X):
        """Codes of X, one row per predictor in the order of fit. If the
        encoder was fitted on a DataFrame, the columns of a DataFrame are found
        by name; otherwise columns go by position."""
        cols, n = self._columns_in_fit_order(X)
        codes = np.empty((self.n_features, n), dtype=np.uint16)
        for j, (enc, col) in enumerate(zip(self.columns, cols)):
            codes[j] = enc.transform(col)
        return codes

    def _columns_in_fit_order(self, X):
        names, cols, n, from_df = columns_of(X)
        if from_df and self.from_dataframe:
            if self.column_labels is None:      # saved by 0.1.0: names as text only
                if len(set(self.feature_names)) < len(self.feature_names):
                    twice = sorted({c for c in self.feature_names
                                    if self.feature_names.count(c) > 1})
                    raise ValueError(
                        "This model was saved by fastchaid 0.1.0, which stored column names "
                        "as text, and several of its columns have the same text: "
                        f"{_listed(twice)}. Its columns cannot be matched by name. Refit the "
                        "model, or pass a NumPy array with the columns in the order used in "
                        "fit.")
                order = column_order(self.feature_names, names)
            else:
                order = column_order(self.column_labels, list(X.columns))
            cols = [cols[j] for j in order]
        if len(cols) != self.n_features:
            raise ValueError(f"X has {len(cols)} features, but the model was fitted with "
                             f"{self.n_features}")
        return cols, n

    def mark_seen(self, codes):
        """Records which codes occur in the training rows."""
        self.seen = []
        for enc, c in zip(self.columns, codes):
            seen = np.zeros(enc.n_codes, dtype=bool)
            seen[c] = True
            self.seen.append(seen)

    def new_values(self, X, codes, predictors):
        """Values of the given predictors that had no training data and that no
        split can place, as text: "'colour' (3 rows, e.g. 'green')"."""
        if self.seen is None:
            return []
        out, cols = [], None
        for j in predictors:
            enc = self.columns[j]
            new = ~self.seen[j]
            if enc.kind == KIND_ORDINAL:       # placed next to a neighbour
                new[:enc.n_categories] = False
            hit = new[codes[j]]
            count = int(hit.sum())
            if not count:
                continue
            cols = self._columns_in_fit_order(X)[0] if cols is None else cols
            missing = codes[j] == enc.missing_code
            valued = np.flatnonzero(hit & ~missing)
            if len(valued):
                example = _object_values(_take(cols[j], np.arange(len(hit)) == valued[0]))[0]
                example = example.item() if isinstance(example, np.generic) else example
                what = f"e.g. {example!r}"
            else:
                what = "missing"
            label = enc.name if self.column_labels is None else self.column_labels[j]
            out.append(f"{label!r} ({count} row{'s' if count > 1 else ''}, {what})")
        return out

    def arrays(self):
        """Per-predictor arrays for the compiled code: n_codes, kind, missing_code."""
        n_codes = np.array([c.n_codes for c in self.columns], dtype=np.int32)
        kind = np.array([c.kind for c in self.columns], dtype=np.int32)
        missing = np.array([c.missing_code for c in self.columns], dtype=np.int32)
        return n_codes, kind, missing


def _take(col, mask):
    if mask.all():
        return col
    if is_series(col):
        return col[mask]
    return np.asarray(col)[mask]


def _resolve_types(names, cols, predictor_types):
    if predictor_types is None:
        return [default_type(c) for c in cols]
    if isinstance(predictor_types, dict):
        unknown = set(map(str, predictor_types)) - set(names)
        if unknown:
            raise ValueError(f"predictor_types names unknown features: {sorted(unknown)}")
        given = {str(k): v for k, v in predictor_types.items()}
        return [given.get(name) or default_type(col) for name, col in zip(names, cols)]
    types = list(predictor_types)
    if len(types) != len(cols):
        raise ValueError(f"predictor_types has {len(types)} entries for {len(cols)} features")
    return [t if t is not None else default_type(c) for t, c in zip(types, cols)]


# ---------------------------------------------------------------------------
# Target and weights


def encode_classes(y, ordinal=False):
    """(codes int32 with -1 for missing, classes array) of a categorical target.

    classes are sorted (scikit-learn's convention); an ordered pandas
    Categorical keeps its category order (the order of an ordinal target)."""
    missing = isna(y)
    if is_series(y) and isinstance(y.dtype, pd.CategoricalDtype):
        classes = np.asarray(y.cat.categories, dtype=object)
        codes = y.cat.codes.to_numpy().astype(np.int32)
        used = np.unique(codes[codes >= 0])
        if not y.dtype.ordered or not ordinal:
            remap = -np.ones(len(classes), dtype=np.int32)
            remap[used] = np.arange(len(used), dtype=np.int32)
            codes = np.where(codes >= 0, remap[np.maximum(codes, 0)], -1).astype(np.int32)
            classes = classes[used]
        return codes, _tidy(classes)
    values = _object_values(y)
    present = values[~missing]
    try:
        classes, inverse = np.unique(present, return_inverse=True)
    except TypeError:
        classes = np.asarray(ColumnEncoder._sorted_unique(present), dtype=object)
        index = {c: i for i, c in enumerate(classes)}
        inverse = np.fromiter((index[v] for v in present), dtype=np.int64, count=len(present))
    codes = np.full(len(values), -1, dtype=np.int32)
    codes[~missing] = inverse
    return codes, _tidy(classes)


def _tidy(classes):
    """Classes as a plain numpy array (numbers stay numbers)."""
    arr = np.asarray(list(classes))
    return arr if arr.dtype != object or len(arr) == 0 else np.asarray(list(classes), dtype=object)


def encode_values(y):
    """Float target values, NaN for missing."""
    values = _object_values(y)
    try:
        out = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise TypeError("the target of a regressor must be numeric") from None
    if out.ndim != 1:
        raise ValueError("y must be 1-dimensional")
    return out


def check_weights(w, n, name):
    if w is None:
        return None
    w = np.asarray(_object_values(w) if is_series(w) else w, dtype=float)
    if w.ndim != 1 or len(w) != n:
        raise ValueError(f"{name} must be 1-dimensional with one value per row of X")
    return w


def usable_rows(y_missing, pred_missing, freq, case):
    """Rows CHAID uses (SPSS "Blank Handling"): target present, at least one
    predictor present, frequency and case weights present and positive."""
    keep = ~y_missing & ~pred_missing.all(axis=1)
    for w in (freq, case):
        if w is not None:
            keep &= np.isfinite(w) & (w > 0)
    return keep
