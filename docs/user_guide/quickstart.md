# Quickstart

## Install

```
pip install fastchaid[pandas]
```

## Fit, predict, read the tree

fastchaid's estimators follow scikit-learn's interface: `fit`,
`predict`, `predict_proba`, `score`, `get_params` / `set_params`.

```python
>>> import numpy as np
>>> from fastchaid import CHAIDClassifier, CHAIDRegressor
>>> rng = np.random.default_rng(1)
>>> n = 3000
>>> X = np.column_stack([rng.integers(0, 5, n), rng.normal(size=n)])
>>> y = np.where(X[:, 0] + X[:, 1] + rng.normal(0, 1, n) > 2, "yes", "no")
>>> clf = CHAIDClassifier().fit(X, y)
>>> clf.classes_
array(['no', 'yes'], dtype='<U3')
>>> clf.predict(X[:3])
array(['yes', 'yes', 'yes'], dtype='<U3')
>>> float(clf.score(X, y)) > 0.75
True

```

The tree prints as text or as rules:

```python
>>> print(clf.to_text().splitlines()[0])
root: node 0, n=3000, class=yes (p=0.510)  -> split on x0 (adj. p=9.71e-250)

```

A regressor works the same way:

```python
>>> reg = CHAIDRegressor().fit(X, X[:, 0] * 2 + X[:, 1])
>>> float(reg.score(X, X[:, 0] * 2 + X[:, 1])) > 0.9
True

```

## Default settings

The defaults are IBM SPSS Modeler's: merge and split thresholds 0.05,
nodes of at least 100 rows are split, children have at least 50 rows,
depth at most 5, at most 1000 nodes. See [Kass vs SPSS](kass_vs_spss.md)
for how to get Kass's original behaviour.

## Predictor types and missing values

Each predictor is **nominal**, **ordinal** or **continuous**. By default,
numeric columns are continuous, ordered pandas categoricals are ordinal and
everything else (strings, booleans, unordered categoricals) is nominal.
Override with `predictor_types`, a list in column order or a dict by column
name:

```python
>>> clf = CHAIDClassifier(predictor_types=["ordinal", "continuous"]).fit(X, y)
>>> [c.type for c in clf.encoder_.columns]
['ordinal', 'continuous']

```

Continuous predictors are binned into 10 groups with SPSS's binning rule.
Missing values (`NaN`, `None`, `pd.NA`) form their own category; for ordinal
predictors this is Kass's *floating* category, which may join any group.
Rows without a target value, or without any predictor value, are not used.

## pandas

DataFrames, Series, categoricals, pandas string columns and nullable
types (`Int64`, `boolean`) work directly; column names become the feature
names in the tree's rules. `set_output(transform="pandas")` makes
`predict` and `predict_proba` return a Series / DataFrame with the input's
index:

```python
>>> import pandas as pd
>>> df = pd.DataFrame({"grade": pd.Categorical(rng.choice(list("ABC"), n),
...                                           ordered=True),
...                    "amount": rng.normal(size=n)})
>>> target = (df["grade"] == "C") & (df["amount"] > 0)
>>> clf = CHAIDClassifier().set_output(transform="pandas").fit(df, target)
>>> clf.predict_proba(df.head(2)).columns.tolist()
[False, True]

```

### Column order when predicting

A model fitted on a DataFrame finds the columns of a new DataFrame **by
name**, so their order does not matter. Names can be anything pandas allows as
a column label (text, numbers, dates, ...); the number `1` and the text `"1"`
are different names. Missing, additional or duplicated
column names are an error:

```python
>>> reordered = df[["amount", "grade"]]
>>> bool((clf.predict(reordered) == clf.predict(df)).all())
True

```

A NumPy array has no column names, so its columns are read **by position**:
they must be in the order used in `fit`, and fastchaid cannot detect that two
of them were swapped. (If the model was fitted on a DataFrame whose column
names are all text, predicting from an array gives a warning.) When you convert a DataFrame to an array, select
the columns in a saved order first:

```python
>>> columns = ["amount", "score"]          # save this list with the model
>>> data = pd.DataFrame({"score": rng.normal(size=n), "amount": rng.normal(size=n)})
>>> model = CHAIDClassifier().fit(data[columns].to_numpy(), data["amount"] > 0)
>>> bool(model.score(data[columns].to_numpy(), data["amount"] > 0) > 0.9)
True
>>> bool(model.score(data.to_numpy(), data["amount"] > 0) > 0.9)   # wrong order
False

```

## Weights

`fit` takes `sample_weight`, the frequency weights (a weight of 2 counts a
row twice; scikit-learn passes this argument through pipelines and grid
search), and `case_weight`, SPSS's case (analysis) weights, which enter the
tests through iteratively fitted expected frequencies.

## Using scikit-learn's tools

```python
>>> from sklearn.model_selection import cross_val_score
>>> scores = cross_val_score(CHAIDClassifier(n_jobs=1), X, y, cv=3)
>>> bool(scores.mean() > 0.7)
True

```
