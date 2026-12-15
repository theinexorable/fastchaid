# Feature importance

Two measures, both computed during `fit` for single trees and ensembles,
both summing to 1:

| Attribute | Measure | Question it answers |
|---|---|---|
| `feature_importances_` (alias `feature_importance`) | chi-square importance (CSI) | how much each predictor's splits explain, by CHAID's own tests |
| `predictor_importance` | exact variance-based importance | how much of the model's prediction varies with each predictor alone |

```python
>>> import numpy as np
>>> from fastchaid import CHAIDClassifier
>>> rng = np.random.default_rng(3)
>>> n = 6000
>>> strong = rng.integers(0, 2, n)
>>> medium = rng.normal(size=n)
>>> copy = 0.9 * medium + 0.44 * rng.normal(size=n)   # correlated, no effect
>>> noise = rng.normal(size=n)
>>> X = np.column_stack([strong, medium, copy, noise])
>>> y = (strong + 0.8 * medium + rng.normal(size=n) > 0.9).astype(int)
>>> clf = CHAIDClassifier().fit(X, y)
>>> clf.feature_importances_.round(2)
array([0.35, 0.65, 0.  , 0.  ])
>>> clf.predictor_importance.round(2)
array([0.3, 0.7, 0. , 0. ])

```

## Chi-square importance (CSI)

For each split on predictor j: max(0, X^2 - df) / N, where X^2 is the
split's own test statistic (Pearson, likelihood ratio, or the ordinal
row-effects H^2), df its degrees of freedom and N the root's rows;
continuous target: max(0, SS_between - df1 x MS_within) / SS_total of the
root. Subtracting the degrees of freedom removes what a split scores by
chance. Ensembles average the trees' normalised CSI (boosting: weighted by
model weight).

It is **not** scikit-learn's impurity importance (MDI). On fully grown
trees, MDI credits noise and correlated copies; CHAID splits only when a
Bonferroni-adjusted test passes, so CSI picks up far less noise.

## Exact variance-based importance

S_j = V(E(f | X_j)) / V(f): for every category or bin g of predictor j,
predict every training row with j set to g, average, and take the variance
of these averages (weighted by g's share of rows) relative to the variance of
the predictions. For a classifier f is each class's probability, averaged
over classes. This is the quantity SPSS Modeler estimates by Monte Carlo
sampling for its "predictor importance" chart, computed exactly: no
sampling and no seed. Like SPSS's, it treats predictors as independent.
