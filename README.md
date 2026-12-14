# fastchaid

Fast CHAID decision trees and CHAID ensembles for Python, with a scikit-learn compatible API.

- **Algorithms:** CHAID following Kass (1980), with an IBM SPSS Modeler compatibility switch, and Exhaustive CHAID (Biggs, de Ville & Suen, 1991); nominal, ordinal and continuous targets; case and frequency weights.
- **Ensembles:** bagging (including random subspace ensembles and random forests) and boosting (AdaBoost / SAMME).
- **Predictor importance:** chi-square importance (`feature_importances_`) and an exact variance-based importance (`predictor_importance`).
- **Speed:** compiled Cython core and multi-threading with the standard library; numpy is the only required dependency (pandas and scikit-learn are supported when installed).
- **Python:** 3.12 and newer, including free-threaded builds.

## Status

In development; not yet usable. The agreed design is recorded in [docs/developer/design.md](docs/developer/design.md). The first release will be 0.1.0.

## Building from source

Needs Python 3.12+ and a C compiler (on Windows: Visual Studio Build Tools, "Desktop development with C++").

```
pip install meson-python meson ninja cython pytest
pip install -e . --no-build-isolation
pytest
```

After changing a Cython file, the next `import fastchaid` recompiles it automatically.

## Licence

BSD-3-Clause; see [LICENSE](LICENSE).
