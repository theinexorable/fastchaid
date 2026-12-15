# fastchaid

Fast CHAID decision trees and CHAID ensembles for Python, with a scikit-learn compatible API.

- **Algorithms:** CHAID following Kass (1980), with an IBM SPSS Modeler compatibility switch, and Exhaustive CHAID (Biggs, de Ville & Suen, 1991); nominal, ordinal and continuous targets; case and frequency weights.
- **Ensembles:** bagging (including random subspace ensembles and random forests) and boosting (AdaBoost / SAMME).
- **Predictor importance:** chi-square importance (`feature_importances_`) and an exact variance-based importance (`predictor_importance`).
- **Speed:** compiled Cython core and multi-threading with the standard library; numpy is the only required dependency (pandas and scikit-learn are supported when installed).
- **Python:** 3.12 and newer, including free-threaded builds.

## Example

```python
import fastchaid
import fastchaid.ensemble as fce

tree = fastchaid.CHAIDClassifier().fit(X, y)          # SPSS default limits
print(tree.to_text())
forest = fce.CHAIDClassifier(max_features="sqrt", feature_scope="node",
                             combining_rule="highest_mean_probability").fit(X, y)
forest.predict_proba(X_new)
```

## Status

Feature-complete for the first release, 0.1.0 (not yet on PyPI). Documentation: `docs/` (build with `zensical build --strict`); the design record with every decision is [docs/developer/design.md](docs/developer/design.md).

## Building from source

Needs Python 3.12+ and a C compiler (on Windows: Visual Studio Build Tools, "Desktop development with C++").

```
pip install --group dev
pip install -e . --no-build-isolation
pytest                      # pytest --benchmark also runs the benchmarks
```

After changing a Cython file, the next `import fastchaid` recompiles it automatically.

## Licence

BSD-3-Clause; see [LICENSE](LICENSE).
