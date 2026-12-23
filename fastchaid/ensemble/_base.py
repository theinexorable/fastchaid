"""Shared ensemble machinery (design record, sections 9.2 and 10): options and
their checks, the seed, encoding once, prediction through all trees in row
blocks, and the two public ensemble classes."""

import math
import numbers

import numpy as np

from .. import _dispatch, _importance
from .._estimators import (
    _CHAIDBase,
    _ClassifierMixin,
    _RegressorMixin,
    _choice,
    _int,
    _same,
)
from . import _bagging, _boosting, _combine, _measures

MASK64 = (1 << 64) - 1
# random streams: tag << 56 | tree << 32 (| node, added by the compiled grower)
TAG_BOOTSTRAP, TAG_TREE_SUBSET, TAG_NODE_SUBSET, TAG_TIES = 1, 2, 3, 4


def stream(tag, m=0, extra=0):
    return (tag << 56) | (m << 32) | extra


class _Options:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _EnsembleBase(_CHAIDBase):
    _fitted_attribute = "trees_"
    _rules = ()
    _default_rule = None

    @classmethod
    def _display_name(cls):
        return "ensemble." + cls.__name__

    # -- options
    def _resolve_seed(self):
        rs, seed = self.random_state, self.seed
        if seed is not None:
            if not _same(rs, 666):
                raise ValueError("set either random_state or its alias seed, not both")
            rs = seed
        if rs is None:
            return int(np.random.SeedSequence().entropy) & MASK64
        if isinstance(rs, np.random.Generator):
            return int(rs.integers(0, 2**63))
        if isinstance(rs, np.random.RandomState):
            return int(rs.randint(0, 2**31 - 1))
        if isinstance(rs, bool) or not isinstance(rs, numbers.Integral):
            raise TypeError(f"random_state must be an integer, None or a numpy random "
                            f"generator, got {rs!r}")
        if rs < 0:
            raise ValueError(f"random_state must be non-negative, got {rs}")
        return int(rs) & MASK64

    def _resolve_options(self, n_features):
        given = [n for n in ("ensemble", "ensemble_method", "goal") if getattr(self, n) is not None]
        if len(given) > 1:
            raise ValueError(f"set at most one of ensemble, ensemble_method and goal; got {given}")
        kind = "bagging"
        if given:
            name = given[0]
            value = getattr(self, name)
            if name == "goal":
                _choice("goal", value, ("stability", "accuracy"))
                kind = "bagging" if value == "stability" else "boosting"
            else:
                _choice(name, value, ("bagging", "boosting"))
                kind = value
        _choice("feature_scope", self.feature_scope, ("tree", "node"))
        if kind == "boosting":
            for name, used in (("max_features", self.max_features is not None),
                               ("feature_scope", self.feature_scope != "tree"),
                               ("combining_rule", self.combining_rule is not None),
                               ("out_of_bag", self.out_of_bag is not False)):
                if used:
                    raise ValueError(f"{name} applies to bagging only; boosting combines its "
                                     "trees by weighted vote / weighted median and has no "
                                     "out-of-bag rows")
        k = _max_features(self.max_features, n_features)
        if self.feature_scope == "node" and k is None:
            raise ValueError("feature_scope='node' needs max_features (random predictor "
                             "subsets)")
        if self.n_estimators is None:
            M = 100 if k is not None else 10
        else:
            _int("n_estimators", self.n_estimators, 1, 1 << 24)
            M = int(self.n_estimators)
        rule = self.combining_rule
        if kind == "bagging":
            rule = self._default_rule if rule is None else rule
            _choice("combining_rule", rule, self._rules)
        else:
            rule = self._boosting_rule
        oob = self.out_of_bag
        if not (oob is False or oob is True or callable(oob)):
            raise ValueError("out_of_bag must be False, True or a scoring function "
                             "score(y_true, y_pred)")
        return _Options(kind=kind, M=M, k=k, scope=self.feature_scope, rule=rule, oob=oob,
                        seed=self._resolve_seed(), P=n_features)

    # -- fitting
    def fit(self, X, y, sample_weight=None, case_weight=None):
        """Grows the ensemble.

        Parameters
        ----------
        X : array-like or DataFrame of shape (n_samples, n_features)
            The column names of a DataFrame must be unique.
        y : array-like of shape (n_samples,)
        sample_weight : array-like of shape (n_samples,), default=None
            Frequency weights.
        case_weight : array-like of shape (n_samples,), default=None
            SPSS case (analysis) weights.

        Returns
        -------
        self
        """
        d = self._prepare_fit(X, y, sample_weight, case_weight)
        opts = self._resolve_options(self.n_features_in_)
        f_eff = (np.ones(len(d.usable)) if d.f is None else d.f) * d.usable
        if opts.kind == "bagging":
            trees, weights, inbag = _bagging.fit(self, d, opts, f_eff)
            errors = None
        else:
            trees, weights, errors = _boosting.fit(self, d, opts, f_eff)
            inbag = None
        self.trees_ = trees
        self.estimator_weights_ = np.asarray(weights, dtype=float)
        if errors is not None:
            self.estimator_errors_ = np.asarray(errors, dtype=float)
        elif hasattr(self, "estimator_errors_"):
            del self.estimator_errors_
        self.ensemble_ = opts.kind
        self.n_estimators_ = opts.M
        self.max_features_ = opts.k if opts.k is not None else self.n_features_in_
        self.combining_rule_ = opts.rule
        self.random_state_ = opts.seed
        self._n_classes = d.n_classes
        self.measures_ = _measures.compute(self, d, opts, f_eff)
        for name in ("oob_score_", "oob_decision_function_", "oob_prediction_"):
            if hasattr(self, name):
                delattr(self, name)
        if opts.kind == "bagging" and opts.oob is not False:
            _bagging.out_of_bag(self, d, opts, f_eff, inbag)
        self.feature_importances_ = _importance.csi(self.trees_, self.n_features_in_,
                                                    self.estimator_weights_)
        self._predictor_importance = _importance.predictor_importance(
            self.trees_, self._linear_outputs(), d.codes, d.rows, d.f, d.n_codes,
            n_jobs=self.n_jobs, combined=self._combined_from_nodes)
        return self

    def _linear_outputs(self):
        """Per-tree node outputs whose sum is the combined prediction, or
        None if the combining rule is not linear (section 11.2)."""
        rule, M = self.combining_rule_, len(self.trees_)
        w = self.estimator_weights_
        if rule == "mean":
            return [t.mean / M for t in self.trees_]
        if rule == "highest_mean_probability":
            return [t.proba / M for t in self.trees_]
        if rule in ("voting", "samme"):
            share = np.ones(M) / M if rule == "voting" else w / w.sum()
            return [np.eye(t.n_classes)[t.node_prediction()] * share[i]
                    for i, t in enumerate(self.trees_)]
        return None

    def _combined_from_nodes(self, nodes):
        out = self._combine_block(self._tree_outputs(nodes), 0)
        return out if self._target == "continuous" else out[1]

    # -- prediction through all trees, in row blocks
    def _block_size(self):
        width = len(self.trees_) * max(1, getattr(self, "_n_classes", 1))
        return int(max(256, min(65536, 4_000_000 // max(1, width))) // 8 * 8)

    def _tree_outputs(self, nodes):
        """(M, b, C) probabilities or (M, b) values of the trees at `nodes`."""
        if self._target == "continuous":
            return np.stack([t.mean[nodes[m]] for m, t in enumerate(self.trees_)])
        return np.stack([t.proba[nodes[m]] for m, t in enumerate(self.trees_)])

    def _combine_block(self, out, block_index):
        if self._target == "continuous":
            return _combine.values(out, self.combining_rule_, self.estimator_weights_)
        rng = None
        if self.combining_rule_ == "samme":
            rng = np.random.default_rng([self.random_state_, TAG_TIES, block_index])
        return _combine.classes(out, self.combining_rule_, self.estimator_weights_, rng)

    def _run_blocks(self, codes, fn):
        n = codes.shape[1]
        n_codes = self.encoder_.arrays()[0]
        block = self._block_size()

        def run(s, e):
            nodes = _dispatch.apply_trees(self.trees_, codes[:, s:e], n_codes)
            return fn(nodes, s // block, s, e)

        return _dispatch.map_blocks(run, n, block, self.n_jobs)

    def _predict_parts(self, X):
        codes = self._codes(X)
        return self._run_blocks(
            codes, lambda nodes, i, s, e: self._combine_block(self._tree_outputs(nodes), i))

    def apply(self, X):
        """Node where each row ends in each tree, shape (n_samples, n_estimators)."""
        codes = self._codes(X)
        parts = self._run_blocks(codes, lambda nodes, i, s, e: nodes)
        return np.concatenate(parts, axis=1).T

    def _all_trees(self):
        return self.trees_

    # -- exports, per tree
    def _tree(self, tree):
        self._check_fitted()
        if not 0 <= tree < len(self.trees_):
            raise IndexError(f"tree must be in 0..{len(self.trees_) - 1}")
        return self.trees_[tree]

    def to_text(self, tree=0):
        """Tree number ``tree`` as indented text."""
        return self._tree(tree).to_text(self.encoder_.columns, self._classes_for_export())

    def to_rules(self, tree=0):
        """Tree number ``tree`` as rules, one per leaf."""
        return self._tree(tree).to_rules(self.encoder_.columns, self._classes_for_export())

    def to_frame(self, tree=0):
        """Tree number ``tree`` as a DataFrame (needs pandas)."""
        return self._tree(tree).to_frame(self.encoder_.columns, self._classes_for_export())


def _max_features(value, P):
    if value is None:
        return None
    if isinstance(value, str):
        if value == "sqrt":
            return max(1, int(math.sqrt(P)))
        if value == "log2":
            return max(1, int(math.log2(P))) if P > 1 else 1
        raise ValueError(f"max_features must be None, an integer, a fraction, 'sqrt' or "
                         f"'log2', got {value!r}")
    if isinstance(value, bool):
        raise TypeError("max_features must not be a boolean")
    if isinstance(value, numbers.Integral):
        if not 1 <= value <= P:
            raise ValueError(f"max_features must be in 1..{P} (the number of predictors), "
                             f"got {value}")
        return int(value)
    if isinstance(value, numbers.Real):
        if not 0.0 < value <= 1.0:
            raise ValueError(f"a fractional max_features must be in (0, 1], got {value}")
        return max(1, int(value * P))
    raise TypeError(f"max_features must be None, an integer, a fraction, 'sqrt' or 'log2', "
                    f"got {value!r}")


class CHAIDClassifier(_ClassifierMixin, _EnsembleBase):
    """Ensemble of CHAID classification trees (bagging or SAMME boosting).

    Takes every parameter of :class:`fastchaid.CHAIDClassifier` plus the
    ensemble options.

    Parameters
    ----------
    target : {"nominal", "ordinal"}, default="nominal"
        Measurement level of the target (see the single-tree classifier).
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
        trees splits on. Such a row stops at the split and gets that node's
        prediction.

    ensemble : {"bagging", "boosting"} or None, default=None
        Ensemble type; None (with ``ensemble_method`` and ``goal`` also None)
        means bagging. Set at most one of ``ensemble``, ``ensemble_method``
        and ``goal``.
    ensemble_method : {"bagging", "boosting"} or None, default=None
        Alias of ``ensemble``.
    goal : {"stability", "accuracy"} or None, default=None
        SPSS's wording: stability = bagging, accuracy = boosting.
    n_estimators : int or None, default=None
        Number of trees (bagging) or boosting rounds; None: 10, or 100 with
        random predictor subsets.
    max_features : int, float, "sqrt", "log2" or None, default=None
        Bagging only: random predictor subsets of this size (None: all
        predictors, i.e. SPSS bagging).
    feature_scope : {"tree", "node"}, default="tree"
        Bagging with ``max_features``: one subset per tree (random subspace)
        or a new subset at every node.
    combining_rule : str or None, default=None
        Bagging only. Classifier: "voting" (default), "highest_probability",
        "highest_mean_probability"; regressor: "mean" (default), "median".
    out_of_bag : bool or callable, default=False
        Bagging only: score each row with the trees that did not see it;
        a callable is used as ``score(y_true, y_pred)``.
    random_state : int, None or numpy Generator, default=666
        Seed of the bootstrap samples, predictor subsets and SAMME's
        tie-breaking; the same seed gives the same ensemble for any n_jobs.
    seed : int or None, default=None
        Alias of ``random_state`` (leave ``random_state`` at its default).

    Attributes
    ----------
    trees_ : list of Tree
        The fitted trees (for boosting, only those kept in the ensemble).
    estimator_weights_ : ndarray
        Model weight of each tree (1 for bagging).
    estimator_errors_ : ndarray
        Boosting: the weighted error of every round, kept or not.
    ensemble_, n_estimators_, max_features_, combining_rule_, random_state_
        The resolved options.
    measures_ : dict
        SPSS model measures on the training data: accuracy (classifier) or
        R^2 (regressor) of the naive model, the reference model (one tree on
        the original data), the ensemble, each base model ("base"), and for
        bagging the diversity of the base models (0-1).
    oob_score_, oob_decision_function_ / oob_prediction_
        With ``out_of_bag``: the out-of-bag score, and the out-of-bag class
        probabilities (classifier) or predictions (regressor) per row (NaN
        where no tree left the row out).

    Examples
    --------
    >>> import numpy as np
    >>> import fastchaid.ensemble as fce
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(1000, 4))
    >>> y = (X[:, 0] + rng.normal(0, 0.5, 1000) > 0).astype(int)
    >>> model = fce.CHAIDClassifier(n_estimators=20, max_features=2,
    ...                             combining_rule="highest_mean_probability")
    >>> model = model.fit(X, y)
    >>> len(model.trees_), model.ensemble_
    (20, 'bagging')
    >>> int(np.argmax(model.feature_importances_))
    0
    """
    _rules = ("voting", "highest_probability", "highest_mean_probability")
    _default_rule = "voting"
    _boosting_rule = "samme"

    def __init__(self, target="nominal", *, method="chaid", compat="kass", alpha_merge=0.05,
                 alpha_split=0.05, resplit=False, alpha_split_merge=0.049, min_parent=100,
                 min_child=50, max_depth=5, max_nodes=1000, chi2="pearson", scores=None,
                 epsilon=0.001, max_iterations=100, max_bins=10, predictor_types=None,
                 n_jobs=-1, warn_unseen=True, ensemble=None, ensemble_method=None, goal=None,
                 n_estimators=None, max_features=None, feature_scope="tree", combining_rule=None,
                 out_of_bag=False, random_state=666, seed=None):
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
        self.ensemble = ensemble
        self.ensemble_method = ensemble_method
        self.goal = goal
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.feature_scope = feature_scope
        self.combining_rule = combining_rule
        self.out_of_bag = out_of_bag
        self.random_state = random_state
        self.seed = seed

    def _parts(self, X):
        parts = self._predict_parts(X)
        pred = np.concatenate([p[0] for p in parts])
        proba = np.concatenate([p[1] for p in parts])
        conf = np.concatenate([p[2] for p in parts])
        return pred, proba, conf

    def predict_proba(self, X):
        """Ensemble class probabilities (vote shares for voting and SAMME)."""
        return self._wrap(X, self._parts(X)[1], columns=list(self.classes_))

    def predict(self, X):
        """Ensemble class (SPSS combining rules)."""
        pred = self._parts(X)[0]
        return self._wrap(X, self.classes_[pred])

    def predict_confidence(self, X):
        """SPSS's probability of the predicted class: for voting the mean
        probability among the trees voting for it, for SAMME the
        model-weighted mean among them, else the combined probability."""
        return self._wrap(X, self._parts(X)[2])


class CHAIDRegressor(_RegressorMixin, _EnsembleBase):
    """Ensemble of CHAID regression trees (bagging or AdaBoost).

    Takes every parameter of :class:`fastchaid.CHAIDRegressor` plus the
    ensemble options.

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
        trees splits on. Such a row stops at the split and gets that node's
        prediction.

    ensemble : {"bagging", "boosting"} or None, default=None
        Ensemble type; None (with ``ensemble_method`` and ``goal`` also None)
        means bagging. Set at most one of ``ensemble``, ``ensemble_method``
        and ``goal``.
    ensemble_method : {"bagging", "boosting"} or None, default=None
        Alias of ``ensemble``.
    goal : {"stability", "accuracy"} or None, default=None
        SPSS's wording: stability = bagging, accuracy = boosting.
    n_estimators : int or None, default=None
        Number of trees (bagging) or boosting rounds; None: 10, or 100 with
        random predictor subsets.
    max_features : int, float, "sqrt", "log2" or None, default=None
        Bagging only: random predictor subsets of this size (None: all
        predictors, i.e. SPSS bagging).
    feature_scope : {"tree", "node"}, default="tree"
        Bagging with ``max_features``: one subset per tree (random subspace)
        or a new subset at every node.
    combining_rule : str or None, default=None
        Bagging only. Classifier: "voting" (default), "highest_probability",
        "highest_mean_probability"; regressor: "mean" (default), "median".
    out_of_bag : bool or callable, default=False
        Bagging only: score each row with the trees that did not see it;
        a callable is used as ``score(y_true, y_pred)``.
    random_state : int, None or numpy Generator, default=666
        Seed of the bootstrap samples, predictor subsets and SAMME's
        tie-breaking; the same seed gives the same ensemble for any n_jobs.
    seed : int or None, default=None
        Alias of ``random_state`` (leave ``random_state`` at its default).

    Attributes
    ----------
    trees_ : list of Tree
        The fitted trees (for boosting, only those kept in the ensemble).
    estimator_weights_ : ndarray
        Model weight of each tree (1 for bagging).
    estimator_errors_ : ndarray
        Boosting: the weighted error of every round, kept or not.
    ensemble_, n_estimators_, max_features_, combining_rule_, random_state_
        The resolved options.
    measures_ : dict
        SPSS model measures on the training data: accuracy (classifier) or
        R^2 (regressor) of the naive model, the reference model (one tree on
        the original data), the ensemble, each base model ("base"), and for
        bagging the diversity of the base models (0-1).
    oob_score_, oob_decision_function_ / oob_prediction_
        With ``out_of_bag``: the out-of-bag score, and the out-of-bag class
        probabilities (classifier) or predictions (regressor) per row (NaN
        where no tree left the row out).

    Examples
    --------
    >>> import numpy as np
    >>> import fastchaid.ensemble as fce
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(1000, 3))
    >>> y = 3 * X[:, 0] + rng.normal(0, 1, 1000)
    >>> model = fce.CHAIDRegressor(ensemble="boosting", n_estimators=5).fit(X, y)
    >>> model.combining_rule_
    'weighted_median'
    """
    _rules = ("mean", "median")
    _default_rule = "mean"
    _boosting_rule = "weighted_median"

    def __init__(self, *, method="chaid", compat="kass", alpha_merge=0.05, alpha_split=0.05,
                 resplit=False, alpha_split_merge=0.049, min_parent=100, min_child=50,
                 max_depth=5, max_nodes=1000, epsilon=0.001, max_iterations=100, max_bins=10,
                 predictor_types=None, n_jobs=-1, warn_unseen=True, ensemble=None,
                 ensemble_method=None, goal=None, n_estimators=None, max_features=None, feature_scope="tree",
                 combining_rule=None, out_of_bag=False, random_state=666, seed=None):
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
        self.ensemble = ensemble
        self.ensemble_method = ensemble_method
        self.goal = goal
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.feature_scope = feature_scope
        self.combining_rule = combining_rule
        self.out_of_bag = out_of_bag
        self.random_state = random_state
        self.seed = seed

    def predict(self, X):
        """Ensemble prediction (mean / median, or AdaBoost's weighted median)."""
        return self._wrap(X, np.concatenate(self._predict_parts(X)))

