"""Single-tree estimators with the scikit-learn interface (design record,
sections 3, 3a-3c and 9.2).

The interface is implemented directly, without inheriting from scikit-learn,
so scikit-learn stays optional; when it is installed, its tools (clone,
pipelines, GridSearchCV, cross_val_score) recognise the estimators.
"""

import inspect
import os
import numbers
import warnings

import numpy as np

from . import _dispatch, _encode, _importance
from ._compat import (
    HAS_SKLEARN,
    NotFittedError,
    data_conversion_warning,
    is_categorical,
    is_dataframe,
    pd,
    sklearn_tags,
)
from ._tree import Tree

_METHODS = ("chaid", "exhaustive")


class _FitData:
    """Encoded training data of one fit (not kept after fit)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

_COMPAT = ("kass", "spss")
_CHI2 = ("pearson", "likelihood")


class _CHAIDBase:
    """Shared machinery of the single-tree estimators and (later) the
    ensembles: parameters, input checks, encoding, growing, routing."""

    _target = None            # "nominal", "ordinal" or "continuous" (set per class)
    _estimator_type = None    # scikit-learn < 1.6 convention
    warn_unseen = True        # for models saved by 0.1.0, which lack the parameter

    # -- parameters (scikit-learn convention: __init__ only stores them)
    @classmethod
    def _get_param_names(cls):
        sig = inspect.signature(cls.__init__)
        return sorted(p.name for p in sig.parameters.values()
                      if p.name != "self" and p.kind != p.VAR_KEYWORD)

    def get_params(self, deep=True):
        """Parameters of this estimator, as a dict."""
        return {name: getattr(self, name) for name in self._get_param_names()}

    def set_params(self, **params):
        """Sets parameters; returns the estimator."""
        valid = self._get_param_names()
        for name, value in params.items():
            if name not in valid:
                raise ValueError(f"invalid parameter {name!r} for estimator "
                                 f"{type(self).__name__}; valid parameters: {valid}")
            setattr(self, name, value)
        return self

    def __repr__(self):
        sig = inspect.signature(type(self).__init__)
        parts = []
        for name in self._get_param_names():
            default = sig.parameters[name].default
            value = getattr(self, name, default)
            if not _same(value, default):
                parts.append(f"{name}={value!r}")
        return f"{self._display_name()}({', '.join(parts)})"

    @classmethod
    def _display_name(cls):
        return cls.__name__

    def __sklearn_tags__(self):
        return sklearn_tags(self, self._estimator_type)

    def set_output(self, *, transform=None):
        """Output container of ``predict`` / ``predict_proba``: "pandas" returns
        a Series / DataFrame with the input's index when X is a DataFrame;
        "default" (or None) returns numpy arrays."""
        if transform not in (None, "default", "pandas"):
            raise ValueError(f"transform must be 'default' or 'pandas', got {transform!r}")
        if transform is not None:
            self._output = transform
        return self

    def _settings(self, n_classes, **extra):
        """Checks the parameters (at fit time) and packs them."""
        return _dispatch.GrowSettings(**self._settings_kw(n_classes), **extra)

    def _settings_kw(self, n_classes):
        """The checked tree parameters as GrowSettings keyword arguments."""
        p = self.get_params()
        _choice("method", p["method"], _METHODS)
        _choice("compat", p["compat"], _COMPAT)
        for name in ("alpha_merge", "alpha_split", "alpha_split_merge"):
            _real(name, p[name], 0.0, 1.0, low_open=True)
        if not isinstance(p["resplit"], (bool, np.bool_)):
            raise TypeError(f"resplit must be True or False, got {p['resplit']!r}")
        if not isinstance(p["warn_unseen"], (bool, np.bool_)):
            raise TypeError(f"warn_unseen must be True or False, got {p['warn_unseen']!r}")
        if p["resplit"] and not p["alpha_split_merge"] < p["alpha_merge"]:
            raise ValueError("alpha_split_merge must be smaller than alpha_merge when "
                             "resplit=True (re-splitting must be stricter than merging)")
        _real("min_parent", p["min_parent"], 0.0, np.inf)
        _real("min_child", p["min_child"], 0.0, np.inf)
        if p["max_depth"] is not None:
            _int("max_depth", p["max_depth"], 0)
        if p["max_nodes"] is not None:
            _int("max_nodes", p["max_nodes"], 1)
        _real("epsilon", p["epsilon"], 0.0, np.inf, low_open=True)
        _int("max_iterations", p["max_iterations"], 1)
        _int("max_bins", p["max_bins"], 2, _encode.MAX_CATEGORIES)
        _dispatch.n_workers(p["n_jobs"])
        kw = dict(method=p["method"], compat=p["compat"], alpha_merge=p["alpha_merge"],
                  resplit=bool(p["resplit"]), alpha_split_merge=p["alpha_split_merge"],
                  alpha_split=p["alpha_split"], min_parent=float(p["min_parent"]),
                  min_child=float(p["min_child"]), max_depth=p["max_depth"],
                  max_nodes=p["max_nodes"], eps=float(p["epsilon"]),
                  max_iter=int(p["max_iterations"]))
        if self._target == "continuous":
            return dict(target="continuous", **kw)
        _choice("chi2", p["chi2"], _CHI2)
        scores = p["scores"]
        if scores is not None:
            scores = np.asarray(scores, dtype=float)
            if self._target != "ordinal":
                raise ValueError("scores apply only to an ordinal target")
            if scores.ndim != 1 or len(scores) != n_classes or not np.isfinite(scores).all():
                raise ValueError(f"scores needs {n_classes} finite values, one per class")
        return dict(target=self._target, n_classes=max(1, n_classes), chi2=p["chi2"],
                    scores=scores, **kw)

    # -- fitting
    def _target_codes(self, y, n):
        """(y for the grower, missing mask, n_classes); sets fitted target
        attributes. Implemented by the subclasses."""
        raise NotImplementedError

    def _prepare_fit(self, X, y, sample_weight, case_weight):
        """Checks and encodes the training data once (shared by all trees of
        an ensemble); sets the fitted input attributes."""
        if X is None:
            raise ValueError("X must not be None")
        _reject_sparse(X)
        names, cols, n, from_df = _encode.columns_of(X)
        if n == 0:
            raise ValueError(f"Found array with 0 sample(s) (shape=({n}, {len(cols)})) while a "
                             "minimum of 1 is required.")
        if not cols:
            raise ValueError(f"Found array with 0 feature(s) (shape=({n}, 0)) while a minimum "
                             "of 1 is required.")
        _reject_complex(cols)
        _reject_objects(cols)
        y = _target_vector(y, n)
        y_codes, y_missing, n_classes = self._target_codes(y, n)
        f = _weights(sample_weight, n, "sample_weight")
        cw = _weights(case_weight, n, "case_weight")
        for name, w in (("sample_weight", f), ("case_weight", cw)):
            if w is not None and not (w > 0).any():
                raise ValueError(f"{name}: all weights are zero (or missing); at least one "
                                 "must be positive")
        settings_kw = self._settings_kw(n_classes)
        encoder = _encode.Encoder()
        pred_missing = encoder.missing_matrix(X)
        usable = _encode.usable_rows(y_missing, pred_missing, f, cw)
        if not usable.any():
            raise ValueError("no usable rows: every row lacks the target, all predictors, "
                             "or a positive weight")
        encoder.fit(X, predictor_types=self.predictor_types, freq=f,
                    max_bins=self.max_bins, row_mask=usable)
        codes = encoder.transform(X)
        encoder.mark_seen(codes if usable.all() else codes[:, usable])
        n_codes, kind, missing_code = encoder.arrays()
        self.encoder_ = encoder
        self.n_features_in_ = encoder.n_features
        if from_df and all(isinstance(c, str) for c in X.columns):
            self.feature_names_in_ = np.asarray(names, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        self.n_samples_fit_ = float(f[usable].sum()) if f is not None else int(usable.sum())
        return _FitData(codes=codes, n_codes=n_codes, kind=kind, missing_code=missing_code,
                        y=y_codes, y_raw=y, f=f, cw=cw, usable=usable,
                        rows=np.flatnonzero(usable), n_classes=n_classes,
                        settings_kw=settings_kw)

    def _grow(self, d, settings, f=None, cw=None, rows=None, use_predictor=None,
              n_jobs=None):
        arrays = _dispatch.grow_tree(d.codes, d.n_codes, d.kind, d.missing_code, d.y,
                                     d.f if f is None else f, d.cw if cw is None else cw,
                                     d.rows if rows is None else rows, settings,
                                     use_predictor=use_predictor,
                                     n_jobs=self.n_jobs if n_jobs is None else n_jobs)
        return arrays

    _fitted_attribute = "tree_"   # the attribute that exists once fitted

    def _check_fitted(self):
        if not hasattr(self, self._fitted_attribute):
            raise NotFittedError(f"This {type(self).__name__} instance is not fitted yet. "
                                 "Call 'fit' with appropriate arguments before using this "
                                 "estimator.")

    def _codes(self, X):
        self._check_fitted()
        if X is None:
            raise ValueError("X must not be None")
        _reject_sparse(X)
        names, cols, n, from_df = _encode.columns_of(X)
        _reject_complex(cols)
        fitted_names = getattr(self, "feature_names_in_", None)
        has_names = from_df and all(isinstance(c, str) for c in X.columns)
        if from_df and self.encoder_.from_dataframe:
            return self._encoded(X)       # matches the columns by name
        if len(cols) != self.n_features_in_:
            raise ValueError(f"X has {len(cols)} features, but {type(self).__name__} is "
                             f"expecting {self.n_features_in_} features as input.")
        if fitted_names is not None:
            warnings.warn(f"X does not have valid feature names, but {type(self).__name__} "
                          "was fitted with feature names", UserWarning, stacklevel=3)
        elif has_names:
            warnings.warn(f"X has feature names, but {type(self).__name__} was fitted "
                          "without feature names", UserWarning, stacklevel=3)
        return self._encoded(X)

    def _encoded(self, X):
        codes = self.encoder_.transform(X)
        if self.warn_unseen:
            used = np.unique(np.concatenate([t.feature for t in self._all_trees()]))
            new = self.encoder_.new_values(X, codes, used[used >= 0])
            if new:
                more = f" and {len(new) - 5} more" if len(new) > 5 else ""
                warnings.warn(
                    f"X has values without training data in {', '.join(new[:5])}{more}. A row "
                    "stops at a split on such a value and gets that node's prediction. "
                    "(warn_unseen=False turns this warning off.)", UserWarning,
                    skip_file_prefixes=(os.path.dirname(__file__),))
        return codes

    # -- importances (section 11.4: read-only properties, results stored by fit)
    @property
    def feature_importance(self):
        """Alias of ``feature_importances_`` (chi-square importance, CSI)."""
        self._check_fitted()
        return self.feature_importances_

    @property
    def predictor_importance(self):
        """Exact variance-based importance (SPSS's "predictor importance"
        measure, computed exactly), from the training data; sums to 1."""
        self._check_fitted()
        return self._predictor_importance

    def _wrap(self, X, values, columns=None):
        if getattr(self, "_output", "default") == "pandas" and is_dataframe(X):
            if values.ndim == 1:
                return pd.Series(values, index=X.index)
            return pd.DataFrame(values, index=X.index, columns=columns)
        return values

    # -- readable exports


class _SingleTree(_CHAIDBase):
    """Fitting, routing and exports of one tree."""

    def _fit_tree(self, X, y, sample_weight, case_weight):
        d = self._prepare_fit(X, y, sample_weight, case_weight)
        arrays = self._grow(d, _dispatch.GrowSettings(**d.settings_kw))
        self.tree_ = Tree(arrays, self._target, d.n_classes)
        self.feature_importances_ = _importance.csi([self.tree_], self.n_features_in_)
        out = self.tree_.mean if self._target == "continuous" else self.tree_.proba
        self._predictor_importance = _importance.predictor_importance(
            [self.tree_], [out], d.codes, d.rows, d.f, d.n_codes, n_jobs=self.n_jobs)
        return d, arrays

    # -- using the fitted tree
    def _all_trees(self):
        return [self.tree_]

    def apply(self, X):
        """Node where each row of X ends, as an int array.

        A row ends at a leaf, or earlier at a node whose split predictor has a
        value without training data at that node (for example a category
        met only now)."""
        codes = self._codes(X)
        return _dispatch.apply(self.tree_, codes, self.encoder_.arrays()[0], n_jobs=self.n_jobs)

    def _classes_for_export(self):
        return None

    def to_text(self):
        """The tree as indented text, one line per node."""
        self._check_fitted()
        return self.tree_.to_text(self.encoder_.columns, self._classes_for_export())

    def to_rules(self):
        """One "IF ... THEN ..." rule per leaf."""
        self._check_fitted()
        return self.tree_.to_rules(self.encoder_.columns, self._classes_for_export())

    def to_frame(self):
        """The tree as a pandas DataFrame, one row per node (needs pandas)."""
        self._check_fitted()
        return self.tree_.to_frame(self.encoder_.columns, self._classes_for_export())

    @property
    def node_count(self):
        self._check_fitted()
        return self.tree_.node_count

    @property
    def n_leaves(self):
        self._check_fitted()
        return self.tree_.n_leaves

    def get_depth(self):
        """Depth of the fitted tree (the root alone has depth 0)."""
        self._check_fitted()
        return self.tree_.max_depth


class _ClassifierMixin:
    """Target handling and scoring shared by the single-tree and ensemble
    classifiers."""

    _target = "nominal"
    _estimator_type = "classifier"

    def _target_codes(self, y, n):
        _choice("target", self.target, ("nominal", "ordinal"))
        self._target = self.target
        if not _encode.is_series(y) and np.asarray(y).dtype.kind == "f" \
                and _float_looks_continuous(np.asarray(y)):
            raise ValueError("Unknown label type: the target looks continuous; "
                             "use CHAIDRegressor for a continuous target")
        if not _encode.is_series(y) and np.asarray(y).dtype.kind == "f" \
                and np.isinf(np.asarray(y)).any():
            raise ValueError("Input y contains infinity.")
        codes, classes = _encode.encode_classes(y, ordinal=self.target == "ordinal")
        self.classes_ = classes
        self.n_classes_ = len(classes)
        return codes, codes < 0, len(classes)

    def score(self, X, y, sample_weight=None):
        """Accuracy (weighted by ``sample_weight``)."""
        pred = np.asarray(self.predict(X))
        y = np.asarray(_target_vector(y, len(pred)))
        w = _weights(sample_weight, len(pred), "sample_weight")
        hit = (pred == y).astype(float)
        return float(np.average(hit, weights=w))

    def _classes_for_export(self):
        return [str(c) for c in self.classes_]

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = True
        return tags


class _RegressorMixin:
    """Target handling and scoring shared by the single-tree and ensemble
    regressors."""

    _target = "continuous"
    _estimator_type = "regressor"

    def _target_codes(self, y, n):
        values = _encode.encode_values(y)
        if np.isinf(values).any():
            raise ValueError("Input y contains infinity.")
        return values, np.isnan(values), 1

    def score(self, X, y, sample_weight=None):
        """Coefficient of determination R^2 (weighted by ``sample_weight``)."""
        pred = np.asarray(self.predict(X), dtype=float)
        y = np.asarray(_target_vector(y, len(pred)), dtype=float)
        w = _weights(sample_weight, len(pred), "sample_weight")
        w = np.ones(len(y)) if w is None else w
        ss_res = np.sum(w * (y - pred) ** 2)
        ss_tot = np.sum(w * (y - np.average(y, weights=w)) ** 2)
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        return float(1 - ss_res / ss_tot)


class CHAIDClassifier(_ClassifierMixin, _SingleTree):
    """CHAID decision tree classifier (nominal or ordinal target).

    Parameters
    ----------
    target : {"nominal", "ordinal"}, default="nominal"
        Measurement level of the target. An ordinal target is tested with
        Goodman's row-effects model; its class order is the sorted order of
        the labels, or the category order of an ordered pandas Categorical.
    chi2 : {"pearson", "likelihood"}, default="pearson"
        Statistic of a nominal target: Pearson X^2 or likelihood-ratio G^2.
    scores : array-like or None, default=None
        Scores of the classes of an ordinal target (default 1, 2, ...).

    method : {"chaid", "exhaustive"}, default="chaid"
        CHAID (Kass 1980) or Exhaustive CHAID (Biggs, de Ville & Suen 1991).
    compat : {"kass", "spss"}, default="kass"
        How the two algorithm differences between Kass's paper and IBM SPSS
        Modeler are handled: the missing category of ordinal predictors, and
        the degrees of freedom of the pairwise merge tests.
    alpha_merge : float, default=0.05
        Kass step 2: two categories are merged while their pairwise test has
        a p-value above this.
    alpha_split : float, default=0.05
        Kass step 4: a node is split when the best predictor's
        Bonferroni-adjusted p-value is at most this.
    resplit : bool, default=False
        Kass step 3: re-split merged groups of three or more categories.
    alpha_split_merge : float, default=0.049
        Threshold of the re-splitting step; must be smaller than
        ``alpha_merge``.
    min_parent : float, default=100
        Nodes with fewer rows (sum of ``sample_weight``) are not split.
    min_child : float, default=50
        Smallest allowed child node; smaller groups are merged.
    max_depth : int or None, default=5
        Maximum depth (the root has depth 0); None for no limit.
    max_nodes : int or None, default=1000
        Maximum number of nodes, grown breadth first; None for no limit.
    epsilon : float, default=0.001
        Convergence of the iterative expected frequencies (case weights,
        ordinal target).
    max_iterations : int, default=100
        Iteration limit of the same.
    max_bins : int, default=10
        Bins of continuous predictors (SPSS binning rule).
    predictor_types : list or dict, default=None
        Measurement level of each predictor: "nominal", "ordinal" or
        "continuous"; a list in column order, or a dict by column name.
        Default: numeric columns continuous, ordered pandas categoricals
        ordinal, everything else nominal.
    n_jobs : int or None, default=-1
        Threads: -1 for all cores, None or 1 for none; small fits never start
        threads, and the tree is the same for every value.
    warn_unseen : bool, default=True
        Warn when predicting rows with values that had no training data
        (including missing values, if there were none), in predictors the
        tree splits on. Such a row stops at the split and gets that node's
        prediction.

    Attributes
    ----------
    classes_ : ndarray
        The class labels.
    tree_ : Tree
        The fitted tree.
    n_features_in_ : int
    feature_names_in_ : ndarray
        Only when X was a DataFrame with string column names.

    Notes
    -----
    ``fit`` takes ``sample_weight`` (frequency weights: a weight of 2 counts
    a row twice) and ``case_weight`` (SPSS case weights, used through the
    iterative expected frequencies). Rows without a target value, without any
    predictor value, or without a positive weight are not used (SPSS "blank
    handling").

    Examples
    --------
    >>> import numpy as np
    >>> from fastchaid import CHAIDClassifier
    >>> rng = np.random.default_rng(0)
    >>> X = rng.integers(0, 4, size=(1000, 2))
    >>> y = np.where(X[:, 0] >= 2, "high", "low")
    >>> clf = CHAIDClassifier().fit(X, y)
    >>> clf.predict([[3, 0], [0, 1]])
    array(['high', 'low'], dtype='<U4')
    >>> clf.feature_importances_.round(2)
    array([1., 0.])
    """
    def __init__(self, target="nominal", *, method="chaid", compat="kass", alpha_merge=0.05,
                 alpha_split=0.05, resplit=False, alpha_split_merge=0.049, min_parent=100,
                 min_child=50, max_depth=5, max_nodes=1000, chi2="pearson", scores=None,
                 epsilon=0.001, max_iterations=100, max_bins=10, predictor_types=None, n_jobs=-1,
                 warn_unseen=True):
        self.target = target
        self.method = method
        self.compat = compat
        self.alpha_merge = alpha_merge
        self.alpha_split = alpha_split
        self.resplit = resplit
        self.alpha_split_merge = alpha_split_merge
        self.min_parent = min_parent
        self.min_child = min_child
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.chi2 = chi2
        self.scores = scores
        self.epsilon = epsilon
        self.max_iterations = max_iterations
        self.max_bins = max_bins
        self.predictor_types = predictor_types
        self.n_jobs = n_jobs
        self.warn_unseen = warn_unseen

    def fit(self, X, y, sample_weight=None, case_weight=None):
        """Grows the tree.

        Parameters
        ----------
        X : array-like or DataFrame of shape (n_samples, n_features)
            Predictors; missing values (NaN, None, pd.NA) are allowed.
            The column names of a DataFrame must be unique.
        y : array-like of shape (n_samples,)
            Class labels; rows with a missing label are not used.
        sample_weight : array-like of shape (n_samples,), default=None
            Frequency weights.
        case_weight : array-like of shape (n_samples,), default=None
            SPSS case weights.

        Returns
        -------
        self
        """
        self._fit_tree(X, y, sample_weight, case_weight)
        return self

    def predict_proba(self, X):
        """Class probabilities of the node where each row ends,
        shape (n_samples, n_classes)."""
        nodes = self.apply(X)
        return self._wrap(X, self.tree_.proba[nodes], columns=list(self.classes_))

    def predict(self, X):
        """Most probable class of the node where each row ends."""
        nodes = self.apply(X)
        return self._wrap(X, self.classes_[self.tree_.node_prediction()[nodes]])


class CHAIDRegressor(_RegressorMixin, _SingleTree):
    """CHAID decision tree regressor (continuous target, ANOVA F tests).

    Parameters
    ----------
    method : {"chaid", "exhaustive"}, default="chaid"
        CHAID (Kass 1980) or Exhaustive CHAID (Biggs, de Ville & Suen 1991).
    compat : {"kass", "spss"}, default="kass"
        How the two algorithm differences between Kass's paper and IBM SPSS
        Modeler are handled: the missing category of ordinal predictors, and
        the degrees of freedom of the pairwise merge tests.
    alpha_merge : float, default=0.05
        Kass step 2: two categories are merged while their pairwise test has
        a p-value above this.
    alpha_split : float, default=0.05
        Kass step 4: a node is split when the best predictor's
        Bonferroni-adjusted p-value is at most this.
    resplit : bool, default=False
        Kass step 3: re-split merged groups of three or more categories.
    alpha_split_merge : float, default=0.049
        Threshold of the re-splitting step; must be smaller than
        ``alpha_merge``.
    min_parent : float, default=100
        Nodes with fewer rows (sum of ``sample_weight``) are not split.
    min_child : float, default=50
        Smallest allowed child node; smaller groups are merged.
    max_depth : int or None, default=5
        Maximum depth (the root has depth 0); None for no limit.
    max_nodes : int or None, default=1000
        Maximum number of nodes, grown breadth first; None for no limit.
    epsilon : float, default=0.001
        Convergence of the iterative expected frequencies (case weights,
        ordinal target).
    max_iterations : int, default=100
        Iteration limit of the same.
    max_bins : int, default=10
        Bins of continuous predictors (SPSS binning rule).
    predictor_types : list or dict, default=None
        Measurement level of each predictor: "nominal", "ordinal" or
        "continuous"; a list in column order, or a dict by column name.
        Default: numeric columns continuous, ordered pandas categoricals
        ordinal, everything else nominal.
    n_jobs : int or None, default=-1
        Threads: -1 for all cores, None or 1 for none; small fits never start
        threads, and the tree is the same for every value.
    warn_unseen : bool, default=True
        Warn when predicting rows with values that had no training data
        (including missing values, if there were none), in predictors the
        tree splits on. Such a row stops at the split and gets that node's
        prediction.

    Attributes
    ----------
    tree_ : Tree
        The fitted tree.
    n_features_in_ : int
    feature_names_in_ : ndarray
        Only when X was a DataFrame with string column names.

    Notes
    -----
    ``fit`` takes ``sample_weight`` (frequency weights) and ``case_weight``
    (SPSS case weights: means and sums of squares are weighted by them).

    Examples
    --------
    >>> import numpy as np
    >>> from fastchaid import CHAIDRegressor
    >>> rng = np.random.default_rng(0)
    >>> X = rng.integers(0, 4, size=(1000, 2))
    >>> y = 10.0 * (X[:, 0] >= 2) + rng.normal(0, 1, 1000)
    >>> reg = CHAIDRegressor().fit(X, y)
    >>> reg.predict([[3, 0], [0, 1]]).round()
    array([10.,  0.])
    """
    def __init__(self, *, method="chaid", compat="kass", alpha_merge=0.05, alpha_split=0.05,
                 resplit=False, alpha_split_merge=0.049, min_parent=100, min_child=50,
                 max_depth=5, max_nodes=1000, epsilon=0.001, max_iterations=100, max_bins=10,
                 predictor_types=None, n_jobs=-1, warn_unseen=True):
        self.method = method
        self.compat = compat
        self.alpha_merge = alpha_merge
        self.alpha_split = alpha_split
        self.resplit = resplit
        self.alpha_split_merge = alpha_split_merge
        self.min_parent = min_parent
        self.min_child = min_child
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.epsilon = epsilon
        self.max_iterations = max_iterations
        self.max_bins = max_bins
        self.predictor_types = predictor_types
        self.n_jobs = n_jobs
        self.warn_unseen = warn_unseen

    def fit(self, X, y, sample_weight=None, case_weight=None):
        """Grows the tree.

        Parameters
        ----------
        X : array-like or DataFrame of shape (n_samples, n_features)
            Predictors; missing values (NaN, None, pd.NA) are allowed.
            The column names of a DataFrame must be unique.
        y : array-like of shape (n_samples,)
            Target values; rows with a missing value are not used.
        sample_weight : array-like of shape (n_samples,), default=None
            Frequency weights.
        case_weight : array-like of shape (n_samples,), default=None
            SPSS case weights.

        Returns
        -------
        self
        """
        self._fit_tree(X, y, sample_weight, case_weight)
        return self

    def predict(self, X):
        """Weighted mean of the node where each row ends."""
        nodes = self.apply(X)
        return self._wrap(X, self.tree_.mean[nodes])


# ---------------------------------------------------------------------------
# Checks


def _same(a, b):
    try:
        if a is b:
            return True
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return False
        return type(a) is type(b) and a == b
    except Exception:
        return False


def _choice(name, value, options):
    if value not in options:
        raise ValueError(f"{name} must be one of {options}, got {value!r}")


def _real(name, value, low, high, low_open=False):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a number, got {value!r}")
    if not (value > low if low_open else value >= low) or not value <= high or value != value:
        bounds = f"{'(' if low_open else '['}{low}, {high}]"
        raise ValueError(f"{name} must be in {bounds}, got {value!r}")


def _int(name, value, low, high=None):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if value < low or (high is not None and value > high):
        raise ValueError(f"{name} must be at least {low}"
                         + (f" and at most {high}" if high is not None else "")
                         + f", got {value!r}")


def _reject_sparse(X):
    if hasattr(X, "tocsr") or hasattr(X, "toarray") and not hasattr(X, "iloc"):
        raise TypeError("Sparse data was passed, but dense data is required; "
                        "use X.toarray() to convert to a dense numpy array.")


def _reject_complex(cols):
    for c in cols:
        if np.asarray(c).dtype.kind == "c":
            raise ValueError("Complex data not supported")


def _reject_objects(cols):
    # values of object columns must be scalars (strings, numbers, booleans,
    # or missing); a dict or list would otherwise fail deep inside encoding
    ok = (str, bytes, numbers.Number, np.generic, type(None))
    for c in cols:
        dtype = getattr(c, "dtype", None)
        if is_categorical(c):
            values = np.asarray(c.cat.categories, dtype=object)
        elif dtype is not None and dtype != object:
            continue
        else:
            values = c.to_numpy() if hasattr(c, "to_numpy") else np.asarray(c)
            if values.dtype != object:
                continue
        for t in set(map(type, values)):
            if not issubclass(t, ok) and not any(_encode._is_missing_scalar(v)
                                                 for v in values if type(v) is t):
                raise TypeError(f"argument must be a string or a number, not '{t.__name__}'")


def _target_vector(y, n):
    if y is None:
        raise ValueError("requires y to be passed, but the target y is None")
    if _encode.is_series(y):
        out = y
    else:
        out = np.asarray(y)
        if out.ndim == 2 and out.shape[1] == 1:
            warnings.warn("A column-vector y was passed when a 1d array was expected. "
                          "Please change the shape of y to (n_samples,), for example "
                          "using ravel().", data_conversion_warning(), stacklevel=4)
            out = out.ravel()
        elif out.ndim != 1:
            raise ValueError(f"y must be 1-dimensional, got shape {out.shape}")
        if out.dtype.kind == "c":
            raise ValueError("Complex data not supported")
    if len(out) != n:
        raise ValueError(f"Found input variables with inconsistent numbers of samples: "
                         f"[{n}, {len(out)}]")
    return out


def _weights(w, n, name):
    w = _encode.check_weights(w, n, name)
    if w is not None and (w < 0).any():
        raise ValueError(f"Negative values in data passed to {name}")
    return w


def _float_looks_continuous(y):
    present = y[~np.isnan(y)]
    return present.size > 0 and not np.all(present == np.round(present))
