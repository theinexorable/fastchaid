"""Prediction speed against scikit-learn's tree and forest (``pytest --benchmark``)."""

import numpy as np
import pytest
from conftest import best_time, record

pytestmark = pytest.mark.benchmark


def test_predict_speed(loans):
    pytest.importorskip("sklearn")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier

    import bench_data
    import fastchaid
    import fastchaid.ensemble as fce

    X, types = bench_data.features(loans)
    y = loans["default_12m"].to_numpy()
    Xtr, ytr, Xte = X.iloc[:100_000], y[:100_000], X.iloc[-100_000:]
    num = (lambda A: A.assign(**{c: A[c].cat.codes.replace(-1, np.nan).astype(float)
                                 for c in bench_data.NOMINAL}))
    tree = fastchaid.CHAIDClassifier(predictor_types=types).fit(Xtr, ytr)
    t1, _ = best_time(lambda: tree.predict_proba(Xte))
    codes = tree.encoder_.transform(Xte)
    t_route, _ = best_time(lambda: tree.tree_.proba[
        __import__("fastchaid._dispatch", fromlist=["x"]).apply(tree.tree_, codes,
                                                               tree.encoder_.arrays()[0])])
    bagged = fce.CHAIDClassifier(n_estimators=100, max_features="sqrt", feature_scope="node",
                                 predictor_types=types).fit(Xtr, ytr)
    t2, _ = best_time(lambda: bagged.predict_proba(Xte), 1)
    dt = DecisionTreeClassifier(max_depth=5, min_samples_leaf=50).fit(num(Xtr), ytr)
    t3, _ = best_time(lambda: dt.predict_proba(num(Xte)))
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1).fit(num(Xtr), ytr)
    t4, _ = best_time(lambda: rf.predict_proba(num(Xte)), 1)
    record(benchmark="predict", rows=100_000, fastchaid_tree_s=round(t1, 4),
           fastchaid_tree_routing_only_s=round(t_route, 4),
           fastchaid_bagging_sqrt_node100_s=round(t2, 4), sklearn_tree_s=round(t3, 4),
           sklearn_forest100_s=round(t4, 4))
