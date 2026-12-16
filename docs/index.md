# fastchaid

Fast CHAID decision trees and CHAID ensembles for Python, with a scikit-learn
compatible API.

- **CHAID** as in Kass (1980), with a switch for IBM SPSS Modeler's variant,
  and **Exhaustive CHAID** (Biggs, de Ville & Suen 1991).
- **Targets:** nominal, ordinal (Goodman's row-effects model) and continuous
  (ANOVA F tests); frequency and case weights; missing values handled as
  CHAID does (the floating category).
- **Ensembles:** bagging (optionally with random predictor subsets per tree,
  i.e. random subspace, or per split), AdaBoost and SAMME, with the SPSS combining rules and model measures.
- **Importance:** chi-square importance (CSI) and an exact variance-based
  importance, both computed during `fit`.
- **Speed:** a compiled core and threads from the standard library; numpy is
  the only required dependency. pandas and scikit-learn are supported when
  installed.

## Installation

```
pip install fastchaid             # numpy only
pip install fastchaid[pandas]     # with pandas support
```

Prebuilt wheels exist for Windows x64 and Linux (x64 and ARM), CPython 3.12
and newer, including the free-threaded builds. On macOS, pip builds from the
source archive, which needs Apple's command-line tools.

## A first tree

```python
>>> import numpy as np
>>> from fastchaid import CHAIDClassifier
>>> rng = np.random.default_rng(0)
>>> X = rng.integers(0, 4, size=(2000, 3))
>>> y = (X[:, 0] + rng.normal(0, 0.8, 2000) > 1.5).astype(int)
>>> clf = CHAIDClassifier().fit(X, y)
>>> clf.feature_importances_.round(2)
array([1., 0., 0.])
>>> print(clf.to_rules()[0])
IF x0 <= 0 THEN n=491, class=0 (p=0.949) [node 1]

```

Next: the [quickstart](user_guide/quickstart.md).
