"""Fit speed of single trees by size and threads (``pytest --benchmark``);
also checks that every thread count gives the same tree."""

import numpy as np
import pytest
from conftest import best_time, record

pytestmark = pytest.mark.benchmark


@pytest.mark.parametrize("method", ["chaid", "exhaustive"])
@pytest.mark.parametrize("target", ["default_12m", "risk_score"])
@pytest.mark.parametrize("n", [100_000, 400_000])
def test_fit_speed(loans, n, target, method):
    import bench_data
    import fastchaid
    from fastchaid import _dispatch

    X, types = bench_data.features(loans.iloc[:n])
    y = loans[target].to_numpy()[:n]
    Est = fastchaid.CHAIDClassifier if target == "default_12m" else fastchaid.CHAIDRegressor
    first = None
    for jobs in sorted({1, 2, _dispatch.cpu_count()}):
        t, m = best_time(lambda: Est(method=method, n_jobs=jobs, predictor_types=types)
                         .fit(X, y), 2)
        record(benchmark="fit", n=n, target=target, method=method, n_jobs=jobs,
               fit_s=round(t, 4), nodes=int(m.node_count))
        if first is None:
            first = m
        else:
            np.testing.assert_array_equal(first.tree_.value, m.tree_.value)
            np.testing.assert_array_equal(first.tree_.map, m.tree_.map)
