# Changelog

All notable changes, one section per release ([semantic versioning](https://semver.org/)).

## 0.1.2 (unreleased)

### Fixed

- A model saved by 0.1.0 whose column names are different but have the same
  text (the number `1` and the text `"1"`) failed on a DataFrame with an unclear
  pandas error in 0.1.1. The error now explains the cause: 0.1.0 stored names as
  text, so such columns cannot be told apart. Refit the model, or predict from a
  NumPy array with the columns in the order used in `fit`. Models fitted with
  0.1.1 or later are not affected.

## 0.1.1 (2026-12-23)

### Added

- Prediction warns when rows have values without training data in a predictor
  the model splits on. The new parameter `warn_unseen` (default `True`) of all
  four classes turns the warning off.

### Changed

- A model fitted on a DataFrame finds the columns of a new DataFrame by name,
  in any order; column labels can be of any type. Text labels in another order
  were an error before; labels that are not all text were read by position.
- Duplicated column names of a DataFrame are an error, also in `fit`.
- The error for missing or additional columns names them.

### Changed results

- Ordinal predictors that are numbers: a number not seen in training goes with
  its lower neighbour (below the lowest: with the lowest) at prediction time.
  Before, the row stopped at the split. Fitted trees are unchanged.

## 0.1.0 (2026-12-18)

Initial version.

### Single trees

- `fastchaid.CHAIDClassifier` (nominal and ordinal targets) and
  `fastchaid.CHAIDRegressor` (continuous target).
- CHAID following Kass (1980): pairwise merging (`alpha_merge`), optional
  re-splitting of merged groups (`resplit`, `alpha_split_merge`),
  Bonferroni-adjusted choice of the split predictor (`alpha_split`).
- Exhaustive CHAID following Biggs, de Ville & Suen (1991)
  (`method="exhaustive"`), with the Bonferroni multipliers IBM SPSS computes
  for it (as measured by the openCHAID R package): c(c²-1)/6 for nominal
  predictors, c(c-1)/2 for ordinal and floating ones, and 1 when no
  categories are merged.
- `compat="kass"` (default) or `"spss"` for the points where Kass's paper and
  IBM SPSS Modeler differ: the floating missing category of ordinal
  predictors, the degrees of freedom of the merge tests, and re-splitting.
- IBM SPSS Modeler's default limits: `min_parent=100`, `min_child=50`,
  `max_depth=5`, `max_nodes=1000`; nodes grown breadth first.
- Tests: Pearson X^2 or likelihood-ratio G^2 (`chi2`) for a nominal target;
  Goodman's row-effects model with class `scores` for an ordinal target;
  ANOVA F for a continuous target. All p-values computed in log space
  (accurate to about 1e-14), so very significant splits keep their order.
- Predictors: nominal, ordinal and continuous (`predictor_types`, or
  detected from the data); continuous predictors binned with SPSS's rule
  (`max_bins=10`); missing values as their own category (Kass's floating
  category for ordinal predictors); categories met only at prediction time
  stop the row at that node.
- Weights: `sample_weight` (frequency weights) and `case_weight` (SPSS case
  weights, through iteratively fitted expected frequencies: `epsilon`,
  `max_iterations`); rows without a target, without any predictor or without
  a positive weight are skipped (SPSS blank handling).
- `predict`, `predict_proba`, `apply`, `score`; exports `to_text()`,
  `to_rules()`, `to_frame()`; `node_count`, `n_leaves`, `get_depth()`.

### Ensembles (`fastchaid.ensemble`)

- `fastchaid.ensemble.CHAIDClassifier` / `CHAIDRegressor`, taking every
  single-tree parameter plus the ensemble options.
- Bagging (default) with bootstrap replicates as frequency weights; random
  predictor subsets per tree (random subspace) or per node:
  `max_features`, `feature_scope`.
- Boosting (`ensemble="boosting"`, alias `ensemble_method`, or SPSS's
  `goal="accuracy"`): SAMME for a categorical target, AdaBoost for a
  continuous one, as in the SPSS Modeler Algorithms Guide.
- Combining rules: `"voting"` (default, majority voting as in SPSS),
  `"highest_probability"`, `"highest_mean_probability"` for classifiers;
  `"mean"` (default) and `"median"` for regressors; weighted vote / weighted
  median for boosting. `predict_confidence(X)` gives SPSS's probability of
  the predicted class.
- Out-of-bag scoring (`out_of_bag`): `oob_score_`,
  `oob_decision_function_`, `oob_prediction_`.
- SPSS model measures in `measures_`: naive, reference, ensemble and
  per-tree accuracy (or R^2), and the diversity of bagged trees.
- `random_state=666` (alias `seed`); each tree has its own random stream, so
  an ensemble is the same for any `n_jobs`.

### Predictor importance

- Chi-square importance (CSI) as `feature_importances_` (alias
  `feature_importance`): max(0, X^2 - df) / N per split, normalised.
- Exact variance-based importance as `predictor_importance`: the quantity
  SPSS Modeler estimates by Monte Carlo sampling, computed exactly.
- Both computed during `fit`, for single trees and ensembles.

### Speed and parallelism

- Compiled core (Cython and C); threads from Python's standard library
  (`n_jobs=-1` by default); the compiled code releases the GIL, and
  free-threaded Python is supported.
- Small fits run without threads; large trees are grown level by level, big
  nodes split by predictor and by row chunks; bagging grows one tree per
  thread; prediction and importance run in blocks on threads.
- Results never depend on `n_jobs`. Ctrl+C stops a long fit.

### Compatibility

- Python 3.12, 3.13 and 3.14, including the free-threaded builds; numpy is
  the only required dependency.
- pandas (optional): DataFrames, categoricals, string and nullable columns,
  `pd.NA`; `set_output(transform="pandas")` keeps the input's index.
- scikit-learn (optional): its estimator checks pass; works with `clone`,
  pipelines, `GridSearchCV` and `cross_val_score`.
- Wheels for Windows x64 and Linux x64 / ARM; other platforms build from the
  source archive.

### Documentation

- User guide (quickstart, algorithms, Kass vs SPSS, ensembles, feature
  importance, parallelism), API reference, a worked credit-default example,
  benchmark results against scikit-learn, and the full design record.
- Contributor guide: the package lives in `fastchaid/` at the repository
  root (flat layout); an editable install recompiles changed Cython files on
  the next import.
