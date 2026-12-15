"""Cost of the exact variance-based importance within fit (``pytest --benchmark``)."""

import time

import pytest
from conftest import record

pytestmark = pytest.mark.benchmark


@pytest.mark.parametrize("n", [100_000, 400_000])
def test_importance_cost(loans, n, monkeypatch):
    import bench_data
    import fastchaid
    from fastchaid import _estimators, _importance

    X, types = bench_data.features(loans.iloc[:n])
    y = loans["default_12m"].to_numpy()[:n]
    spent = {}
    original = _importance.predictor_importance

    def timed(*a, **k):
        t0 = time.perf_counter()
        out = original(*a, **k)
        spent["s"] = time.perf_counter() - t0
        return out

    monkeypatch.setattr(_estimators._importance, "predictor_importance", timed)
    t0 = time.perf_counter()
    m = fastchaid.CHAIDClassifier(predictor_types=types).fit(X, y)
    total = time.perf_counter() - t0
    record(benchmark="importance", n=n, nodes=int(m.node_count), fit_s=round(total, 3),
           importance_s=round(spent["s"], 3), share=round(spent["s"] / total, 3))
