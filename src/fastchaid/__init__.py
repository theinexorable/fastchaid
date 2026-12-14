"""fastchaid: fast CHAID decision trees and CHAID ensembles.

The estimators are added in later build steps; for now the package only
reports its version.
"""

from importlib.metadata import version as _version

__version__ = _version("fastchaid")

__all__ = ["__version__"]
