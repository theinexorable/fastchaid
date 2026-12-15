"""Ensembles of CHAID trees (design record, section 10): bagging (optionally
with random predictor subsets: random subspace or random forest) and
boosting (AdaBoost for a continuous target, SAMME for a categorical one).

The classes have the same names as the single trees::

    import fastchaid.ensemble as fce
    model = fce.CHAIDClassifier(n_estimators=50, max_features="sqrt")
"""

from ._base import CHAIDClassifier, CHAIDRegressor

__all__ = ["CHAIDClassifier", "CHAIDRegressor"]
