"""fastchaid: fast CHAID decision trees and CHAID ensembles.

Single trees::

    from fastchaid import CHAIDClassifier, CHAIDRegressor

Ensembles of CHAID trees have the same class names in ``fastchaid.ensemble``.
"""

from importlib.metadata import version as _version

from ._estimators import CHAIDClassifier, CHAIDRegressor

__version__ = _version("fastchaid")

__all__ = ["CHAIDClassifier", "CHAIDRegressor", "__version__"]
