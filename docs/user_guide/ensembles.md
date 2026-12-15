# Ensembles

```python
>>> import numpy as np
>>> import fastchaid.ensemble as fce
>>> rng = np.random.default_rng(2)
>>> X = rng.normal(size=(3000, 6))
>>> y = (X[:, 0] + X[:, 1] + rng.normal(0, 1, 3000) > 0).astype(int)
>>> forest = fce.CHAIDClassifier(max_features="sqrt", feature_scope="node",
...                              combining_rule="highest_mean_probability")
>>> forest = forest.fit(X, y)
>>> forest.n_estimators_, len(forest.trees_)
(100, 100)
>>> bool(forest.score(X, y) > 0.75)
True

```

The ensemble classes have the same names as the single trees; use
`import fastchaid.ensemble as fce` when a script needs both. They take every
single-tree parameter plus the options below.

## Bagging (default)

Each tree is grown on a bootstrap replicate (rows drawn with replacement,
represented as frequency weights), as in SPSS Modeler.

- `max_features`: a random subset of predictors (`None` = all, an integer,
  a fraction, `"sqrt"`, `"log2"`);
- `feature_scope="tree"`: one subset per tree (random subspace,
  Ho 1998), or `"node"`: a new subset at every node (random forest,
  Breiman 2001);
- `n_estimators=None`: 10 trees, or 100 with random subsets.

## Boosting

`ensemble="boosting"` (or `ensemble_method="boosting"`, or SPSS's
`goal="accuracy"`): SAMME for a categorical target, AdaBoost (Drucker 1997)
for a continuous one, exactly as in the SPSS guide; records are reweighted
through case weights. Models outside the allowed error range are left out.

## Combining the trees

| | Classifier | Regressor |
|---|---|---|
| Bagging | `"voting"` (default), `"highest_probability"`, `"highest_mean_probability"` | `"mean"` (default), `"median"` |
| Boosting | weighted vote (SAMME) | weighted median (AdaBoost) |

!!! note "Probabilities"
    With `"voting"`, `predict_proba` returns the share of trees voting for
    each class. On data with a rare class almost every tree votes for the
    common class, so these shares rank rows poorly; use
    `combining_rule="highest_mean_probability"` (averaged probabilities)
    when the probabilities matter (AUC, log loss, scores). SPSS's
    probability of the predicted class is `predict_confidence(X)`.

## Out-of-bag scoring

`out_of_bag=True` predicts each row with the trees whose bootstrap sample
left it out: `oob_score_`, and `oob_decision_function_` (classifier) or
`oob_prediction_` (regressor).

## Measures

`measures_` holds SPSS's model measures on the training data: accuracy (or
R^2) of the naive model, a reference single tree, the ensemble and each
tree, and for bagging the diversity of the trees.

## Seeds

`random_state=666` (alias `seed`) makes every fit reproducible; each tree
has its own random stream, so the ensemble is the same for any `n_jobs`.
`random_state=None` gives fresh randomness.
