# Algorithms

## CHAID (Kass 1980)

CHAID grows a tree from the top. At every node, for every predictor:

1. **Merge (Kass step 2).** For each pair of categories that may be merged,
   test the 2 x d table of the pair against the target. Merge the pair with
   the largest p-value if that p-value is above `alpha_merge`, and repeat.
   Nominal predictors may merge any two categories; ordinal (and binned
   continuous) predictors only neighbours.
2. **Re-split (Kass step 3, `resplit=True`).** A merged group of three or
   more categories is split again into two if the best binary split has a
   p-value at most `alpha_split_merge` (which must be smaller than
   `alpha_merge`).
3. **Adjust.** The test of the final grouping is multiplied by a Bonferroni
   multiplier: the number of ways c categories can be reduced to r groups
   (nominal: Stirling numbers of the second kind; ordinal:
   C(c-1, r-1); ordinal with the floating category:
   C(c-2, r-2) + r C(c-2, r-1)).

Then **Kass step 4**: the predictor with the smallest adjusted p-value splits
the node into one child per group, if that p-value is at most
`alpha_split`. Ties go to the smaller unadjusted p-value, then to the first
predictor. Growing stops at nodes that are pure, smaller than `min_parent`,
at `max_depth`, or when no predictor gives two groups; groups smaller than
`min_child` are merged with their most similar neighbour. Nodes are grown
breadth first, and a split that would pass `max_nodes` is not made.

## Exhaustive CHAID (Biggs, de Ville & Suen 1991)

`method="exhaustive"` keeps merging down to two groups and keeps the grouping
with the smallest p-value along the way, so it does not depend on
`alpha_merge`. Its Bonferroni multiplier counts the pairs tried over the merge
steps, as IBM SPSS computes it: c(c²−1)/6 for nominal predictors, c(c−1)/2 for
ordinal ones (with or without missing values), and 1 when nothing is merged.

## Target types and tests

| Target | Estimator | Test |
|---|---|---|
| nominal | `CHAIDClassifier()` | Pearson X^2 (`chi2="pearson"`) or likelihood ratio G^2 (`chi2="likelihood"`) |
| ordinal | `CHAIDClassifier(target="ordinal")` | Goodman's row-effects model, H^2 against independence; class scores `scores` (default 1, 2, ...) |
| continuous | `CHAIDRegressor()` | one-way ANOVA F |

All p-values are computed in log space, so very significant splits keep
their order instead of all becoming 0.

## Missing values: the floating category

A predictor's missing values form one more category. For a nominal predictor
it merges like any other. For an ordinal predictor it is Kass's *floating*
category: under `compat="kass"` it may join any group during merging; under
`compat="spss"` it is set aside and joined afterwards (see
[Kass vs SPSS](kass_vs_spss.md)).

## Continuous predictors: binning

Continuous predictors are cut into at most `max_bins` (10) ordered bins once,
before growing, with SPSS's rule: for each distinct value with total weight
w and cumulative weight c of the smaller values, g = c + (w + 1) / 2, and the
bin is floor(g / (W + 1) * 10); a bin's cut point is its largest value. The
bins then behave as an ordinal predictor.

## Weights

- `sample_weight` (frequency weights): a weight of 2 counts the row twice,
  in the tables, the tests, the stopping rules and the binning.
- `case_weight` (SPSS case or analysis weights): enter the tests through
  expected frequencies fitted iteratively (`epsilon`, `max_iterations`), and
  the means and sums of squares of a continuous target.

## Routing new data

A row follows its group's child at each split. A category never seen in
training, or seen in training but not at that node, stops the row at the
node, which then gives its prediction. An ordinal category without data at a
node goes with its lower neighbour, so ordinal groups stay intervals.

New values are therefore handled by predictor type:

- **continuous**: a value outside the training range goes to the lowest or
  highest group;
- **ordinal, numbers**: a new number goes with its lower neighbour (below the
  lowest training value: with the lowest). A pandas ordered categorical has the
  order it declares, so a category it did not declare in `fit` cannot be placed
  and stops the row;
- **ordinal, text**, and **nominal**: a new category stops the row;
- **missing values**, when training had none: stop the row.

Prediction warns when rows have such values in a predictor the model splits
on. `warn_unseen=False` turns the warning off:

```python
>>> import warnings
>>> import pandas as pd
>>> from fastchaid import CHAIDClassifier
>>> train = pd.DataFrame({"colour": ["red", "blue"] * 500})
>>> clf = CHAIDClassifier().fit(train, train["colour"] == "red")
>>> new = pd.DataFrame({"colour": ["red", "green"]})
>>> with warnings.catch_warnings(record=True) as caught:
...     warnings.simplefilter("always")
...     nodes = clf.apply(new)
>>> print(str(caught[0].message).split(". A row")[0])
X has values without training data in 'colour' (1 row, e.g. 'green')
>>> nodes.tolist()        # "green" stopped at the root, node 0
[2, 0]

```

## Chi-square importance (CSI)

Each split contributes max(0, X^2 - df) / N to its predictor (continuous
target: max(0, SS_between - df1 x MS_within) / SS_total of the root); the
sums are normalised to 1. See [Feature importance](feature_importance.md).
