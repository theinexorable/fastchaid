# Changelog

All notable changes, one section per release ([semantic versioning](https://semver.org/)).

## 0.1.0 (unreleased)

First release.

- `CHAIDClassifier` (nominal and ordinal targets) and `CHAIDRegressor`: CHAID
  following Kass (1980) and Exhaustive CHAID (Biggs, de Ville & Suen 1991),
  with a switch for IBM SPSS Modeler's variant (`compat`) and SPSS's default
  limits; frequency and case weights; SPSS binning of continuous predictors;
  missing values as the floating category.
- `fastchaid.ensemble.CHAIDClassifier` / `CHAIDRegressor`: bagging, random
  subspace ensembles and random forests, AdaBoost and SAMME; SPSS combining
  rules and model measures; out-of-bag scoring.
- Chi-square importance (`feature_importances_`) and the exact
  variance-based `predictor_importance`.
- scikit-learn compatible (its estimator checks pass) without depending on
  it; pandas input and output.
- Compiled core with threads from the standard library; results independent
  of `n_jobs`; free-threaded Python supported.
