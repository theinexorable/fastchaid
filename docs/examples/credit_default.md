# Example: credit default

A synthetic retail loan portfolio (every value randomly generated): predict
default within 12 months from the application data, then read the tree.

```python
>>> import numpy as np
>>> import pandas as pd
>>> from fastchaid import CHAIDClassifier
>>> import fastchaid.ensemble as fce
>>> rng = np.random.default_rng(20261209)
>>> n = 20000
>>> df = pd.DataFrame({
...     "product": pd.Categorical(rng.choice(["mortgage", "card", "loan"], n,
...                                          p=[.3, .3, .4])),
...     "grade": pd.Categorical(rng.integers(1, 9, n), ordered=True),
...     "dti": rng.gamma(4, 8, n).round(1),
...     "income": np.where(rng.random(n) < .05, np.nan, rng.lognormal(10.5, .4, n)),
... })
>>> logit = (-3.2 + .3 * df["grade"].cat.codes + .02 * (df["dti"] - 30)
...          + df["product"].map({"mortgage": -.8, "card": .4, "loan": 0}).astype(float))
>>> y = pd.Series(rng.random(n) < 1 / (1 + np.exp(-logit)), name="default")
>>> train, test = slice(0, 15000), slice(15000, None)

```

## One tree

```python
>>> tree = CHAIDClassifier().fit(df[train], y[train])
>>> [c.type for c in tree.encoder_.columns]
['nominal', 'ordinal', 'continuous', 'continuous']
>>> tree.feature_importances_.round(2)
array([0.26, 0.58, 0.15, 0.01])
>>> print(tree.to_text().splitlines()[0])
root: node 0, n=15000, class=False (p=...)  -> split on grade (adj. p=...)

```

`income` carries no signal and gets almost no importance. Each leaf is a
rule:

```python
>>> rule = tree.to_rules()[0]
>>> rule.startswith("IF grade in")
True

```

## An ensemble with averaged probabilities

```python
>>> from sklearn.metrics import roc_auc_score
>>> forest = fce.CHAIDClassifier(max_features="sqrt", feature_scope="node",
...                              combining_rule="highest_mean_probability",
...                              n_estimators=50).fit(df[train], y[train])
>>> p_tree = tree.predict_proba(df[test])[:, 1]
>>> p_forest = forest.predict_proba(df[test])[:, 1]
>>> bool(roc_auc_score(y[test], p_forest) >= roc_auc_score(y[test], p_tree) - 0.01)
True

```
