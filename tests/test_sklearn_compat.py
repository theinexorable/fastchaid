"""scikit-learn's own estimator checks, and use inside its tools."""

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")
from sklearn.base import clone, is_classifier, is_regressor  # noqa: E402
from sklearn.model_selection import GridSearchCV, cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer  # noqa: E402
from sklearn.utils.estimator_checks import parametrize_with_checks  # noqa: E402

import fastchaid.ensemble as fce  # noqa: E402
from fastchaid import CHAIDClassifier, CHAIDRegressor  # noqa: E402

# small trees can only split if the size limits allow it on the checks' data
SMALL = dict(min_parent=2, min_child=1, n_jobs=1)


@parametrize_with_checks([CHAIDClassifier(**SMALL), CHAIDRegressor(**SMALL),
                          CHAIDClassifier(target="ordinal", **SMALL),
                          CHAIDClassifier(method="exhaustive", compat="spss", **SMALL)])
def test_sklearn_checks(estimator, check):
    check(estimator)


def test_estimator_types():
    assert is_classifier(CHAIDClassifier())
    assert is_regressor(CHAIDRegressor())


def test_clone_and_params():
    est = CHAIDClassifier(target="ordinal", alpha_split=0.01, max_depth=None)
    c = clone(est)
    assert c.get_params() == est.get_params()
    assert repr(c) == "CHAIDClassifier(alpha_split=0.01, max_depth=None, target='ordinal')"
    with pytest.raises(ValueError):
        est.set_params(nonsense=1)


def test_inside_sklearn_tools():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 4, (600, 3)).astype(float)
    y = (X[:, 0] + rng.normal(0, 0.5, 600) > 1.5).astype(int)
    scores = cross_val_score(CHAIDClassifier(min_parent=20, min_child=10), X, y, cv=3)
    assert scores.mean() > 0.7
    pipe = make_pipeline(FunctionTransformer(), CHAIDClassifier(min_parent=20, min_child=10))
    assert pipe.fit(X, y).score(X, y) > 0.7
    grid = GridSearchCV(CHAIDRegressor(min_parent=20, min_child=10),
                        {"max_depth": [1, 3]}, cv=3).fit(X, X[:, 0] * 2.0 + y)
    assert grid.best_params_["max_depth"] in (1, 3)


def bagging_expected_failures(estimator):
    # bootstrap samples drawn with weights are not the samples drawn from
    # repeated rows (scikit-learn's random forests have the same exception)
    if getattr(estimator, "ensemble", None) != "boosting" and \
            type(estimator).__name__ == "CHAIDClassifier":
        return {"check_sample_weight_equivalence_on_dense_data":
                "bootstrap samples differ between weights and repeated rows"}
    return {}


@parametrize_with_checks([
    fce.CHAIDClassifier(n_estimators=3, **SMALL),
    fce.CHAIDRegressor(n_estimators=3, **SMALL),
    fce.CHAIDClassifier(ensemble="boosting", n_estimators=3, **SMALL),
    fce.CHAIDRegressor(ensemble="boosting", n_estimators=3, **SMALL),
], expected_failed_checks=bagging_expected_failures)
def test_sklearn_checks_ensembles(estimator, check):
    check(estimator)
