"""Build step 3: random-number streams for ensembles."""

import numpy as np
import pytest
from scipy import stats

from fastchaid._native import _random as r


def test_reproducible_and_streams_differ():
    assert r._test_stream(666, 3, 5) == r._test_stream(666, 3, 5)
    assert r._test_stream(666, 3, 5) != r._test_stream(666, 4, 5)
    assert r._test_stream(666, 3, 5) != r._test_stream(667, 3, 5)


def test_known_values_are_fixed():
    # Guards against accidental changes to the generator: ensembles fitted
    # with the same seed must stay the same across fastchaid versions.
    assert r._test_stream(666, 0, 3) == [9653242407082367618, 14680577500955066448,
                                         11788159761451867179]


def test_uniform_is_uniform():
    u = np.empty(200_000)
    r._test_uniform(1, 0, u)
    assert u.min() >= 0.0 and u.max() < 1.0
    assert stats.kstest(u, "uniform").pvalue > 1e-4


def test_neighbouring_streams_are_uncorrelated():
    a, b = np.empty(100_000), np.empty(100_000)
    r._test_uniform(5, 10, a)
    r._test_uniform(5, 11, b)
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.02


@pytest.mark.parametrize("bound", [1, 2, 3, 7, 10, 1000])
def test_bounded_is_uniform(bound):
    v = np.array(r._test_bounded(2, 0, bound, 60_000))
    assert v.min() >= 0 and v.max() < bound
    if bound > 1:
        counts = np.bincount(v, minlength=bound)
        assert stats.chisquare(counts).pvalue > 1e-4


def test_bootstrap_unweighted():
    n = 1000
    out, cum = np.empty(n), np.empty(n)
    r._test_bootstrap(3, 0, None, n, n, out, cum)
    assert out.sum() == n
    assert 0.33 < np.mean(out == 0) < 0.41          # about 1/e = 0.37 of rows left out


def test_bootstrap_weighted_follows_frequency_weights():
    f = np.array([1.0, 3.0, 0.0, 6.0])
    draws = 100_000
    out, cum = np.empty(4), np.empty(4)
    r._test_bootstrap(4, 0, f, 4, draws, out, cum)
    assert out.sum() == draws and out[2] == 0
    assert stats.chisquare(out[[0, 1, 3]], f[[0, 1, 3]] / 10 * draws).pvalue > 1e-4


def test_subset_distinct_sorted_and_uniform():
    seen = np.zeros(10)
    out, tmp = np.empty(4, np.int32), np.empty(10, np.int32)
    for stream in range(3000):
        r._test_subset(9, stream, 10, 4, out, tmp)
        assert len(set(out)) == 4 and list(out) == sorted(out)
        seen[out] += 1
    assert stats.chisquare(seen).pvalue > 1e-4
