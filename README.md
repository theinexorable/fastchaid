# fastchaid

Fast CHAID decision trees and CHAID ensembles for Python, with a scikit-learn compatible API.

- **Algorithms:** CHAID following Kass (1980), with an IBM SPSS Modeler compatibility switch, and Exhaustive CHAID (Biggs, de Ville & Suen, 1991); nominal, ordinal and continuous targets; case and frequency weights.
- **Ensembles:** bagging, optionally with a random predictor subset drawn once per tree (random subspace) or at every split, and boosting (AdaBoost / SAMME).
- **Predictor importance:** chi-square importance (`feature_importances_`) and an exact variance-based importance (`predictor_importance`).
- **Speed:** compiled Cython core and multi-threading with the standard library; numpy is the only required dependency (pandas and scikit-learn are supported when installed).
- **Python:** 3.12 and newer, including free-threaded builds.

## Installation

```
pip install fastchaid             # numpy only
pip install "fastchaid[pandas]"   # with pandas support
```

Prebuilt wheels: Windows x64 for CPython 3.12, 3.13, 3.13t, 3.14 and 3.14t. On other platforms pip builds fastchaid from the source archive, which needs a C compiler.

## Example

```python
import fastchaid
import fastchaid.ensemble as fce

tree = fastchaid.CHAIDClassifier().fit(X, y)          # SPSS default limits
print(tree.to_text())
bagged = fce.CHAIDClassifier(max_features="sqrt", feature_scope="node",
                             combining_rule="highest_mean_probability").fit(X, y)
bagged.predict_proba(X_new)
```

## Documentation

The user guide, API reference and benchmarks are in [docs/](https://github.com/theinexorable/fastchaid/tree/main/docs); the design record with every decision is [docs/developer/design.md](https://github.com/theinexorable/fastchaid/blob/main/docs/developer/design.md), and the changes per release are in the [changelog](https://github.com/theinexorable/fastchaid/blob/main/docs/changelog.md).

## Building from source

Needs Python 3.12+ and a C compiler (on Windows: Visual Studio Build Tools, "Desktop development with C++").

```
pip install --group dev
pip install -e . --no-build-isolation
pytest                      # pytest --benchmark also runs the benchmarks
```

After changing a Cython file, the next `import fastchaid` recompiles it automatically.

## Licence

BSD-3-Clause; see [LICENSE](https://github.com/theinexorable/fastchaid/blob/main/LICENSE).
