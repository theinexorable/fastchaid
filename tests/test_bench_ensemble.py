"""Fit speed of ensembles by threads (``pytest --benchmark``); the same seed
must give the same ensemble for every thread count."""

import numpy as np
import pytest
from conftest import best_time, record

pytestmark = pytest.mark.benchmark


@pytest.mark.parametrize("kw", [dict(), dict(n_estimators=100, max_features="sqrt",
                                             feature_scope="node"),
                                dict(ensemble="boosting")], ids=["bagging", "bagging-sqrt-node", "boosting"])
def test_ensemble_speed(loans, kw):
    import bench_data
    import fastchaid.ensemble as fce
    from fastchaid import _dispatch

    n = 100_000
    X, types = bench_data.features(loans.iloc[:n])
    y = loans["default_12m"].to_numpy()[:n]
    first = None
    for jobs in sorted({1, _dispatch.cpu_count()}):
        t, m = best_time(lambda: fce.CHAIDClassifier(n_jobs=jobs, predictor_types=types, **kw)
                         .fit(X, y), 1)
        kind = ("boosting" if kw.get("ensemble") else
                "bagging, max_features=sqrt, feature_scope=node" if kw.get("max_features")
                else "bagging")
        record(benchmark="ensemble", kind=kind, n=n,
               trees=len(m.trees_), n_jobs=jobs, fit_s=round(t, 3))
        if first is None:
            first = m
        else:
            for a, b in zip(first.trees_, m.trees_):
                np.testing.assert_array_equal(a.value, b.value)
