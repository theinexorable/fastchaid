"""Build step 5: encoding predictors, target and weights (_encode)."""

import math

import numpy as np
import pytest

from fastchaid import _encode as E


# --------------------------------------------------------------------------
# SPSS binning


def spss_bins_by_hand(values, weights, k=10):
    """The guide's rule, value by value, as plainly as possible."""
    pairs = sorted(zip(values, weights))
    uniq = sorted(set(values))
    wsum = {u: sum(w for v, w in pairs if v == u) for u in uniq}
    total = sum(weights)
    cuts, prev, cf = [], None, 0.0
    for u in uniq:
        wi = wsum[u]
        g = cf + (wi + 1) / 2 if wi >= 1 else cf + wi / 2
        b = math.floor(g / (total + 1) * k)
        if b != prev:
            cuts.append(u)
            prev = b
        else:
            cuts[-1] = u
        cf += wi
    return cuts


@pytest.mark.parametrize("seed", range(10))
def test_bins_match_the_rule(seed):
    rng = np.random.default_rng(seed)
    v = np.round(rng.normal(size=int(rng.integers(5, 400))), 1)
    w = rng.integers(1, 4, size=len(v)).astype(float)
    if seed % 2:
        w = rng.uniform(0.2, 3, size=len(v))
    assert list(E.spss_bin_cuts(v, w, 10)) == spss_bins_by_hand(list(v), list(w))


def test_bins_equal_frequency_for_distinct_values():
    v = np.arange(1, 1001, dtype=float)
    cuts = E.spss_bin_cuts(v, np.ones(1000), 10)
    assert len(cuts) == 10
    counts = np.bincount(np.searchsorted(cuts, v), minlength=10)
    assert counts.min() >= 99 and counts.max() <= 101


def test_bins_fewer_when_one_value_dominates():
    v = np.r_[np.zeros(900), np.arange(1, 101)]
    cuts = E.spss_bin_cuts(v, np.ones(1000), 10)
    assert cuts[0] == 0.0 and len(cuts) <= 2


def test_bins_fewer_distinct_values_than_bins():
    assert list(E.spss_bin_cuts([3.0, 1.0, 2.0, 1.0], np.ones(4), 10)) == [1.0, 2.0, 3.0]


# --------------------------------------------------------------------------
# Columns


def test_continuous_codes_missing_and_out_of_range():
    enc = E.ColumnEncoder("x", "continuous")
    v = np.arange(100, dtype=float)
    enc.fit(v, np.zeros(100, bool), np.ones(100), 10)
    codes = enc.transform(np.array([-5.0, 0.0, 9.0, 10.0, 99.0, 1e9, np.nan]))
    assert list(codes) == [0, 0, 0, 1, 9, 9, enc.missing_code]
    assert enc.n_codes == 12 and enc.missing_code == 10 and enc.unseen_code == 11
    assert enc.kind == E.KIND_ORDINAL


def test_nominal_codes_sorted_categories_and_unseen():
    enc = E.ColumnEncoder("x", "nominal")
    col = np.array(["b", "a", "c", None, "a"], dtype=object)
    enc.fit(col, E.isna(col), np.ones(5), 10)
    assert list(enc.categories) == ["a", "b", "c"]
    codes = enc.transform(np.array(["c", "a", "zzz", None], dtype=object))
    assert list(codes) == [2, 0, enc.unseen_code, enc.missing_code]
    assert enc.kind == E.KIND_NOMINAL


def test_ordinal_numeric_codes():
    enc = E.ColumnEncoder("x", "ordinal")
    col = np.array([3, 1, 2, 2, 10])
    enc.fit(col, E.isna(col), np.ones(5), 10)
    assert list(enc.categories) == [1, 2, 3, 10]
    # new numbers go with their lower neighbour, below the lowest with the lowest
    assert list(enc.transform(np.array([10, 1, 7, 0, 11]))) == [3, 0, 2, 0, 3]


def test_default_types_numpy():
    assert E.default_type(np.array([1.5, 2.0])) == "continuous"
    assert E.default_type(np.array([1, 2])) == "continuous"
    assert E.default_type(np.array(["a", "b"])) == "nominal"
    assert E.default_type(np.array([True, False])) == "nominal"
    assert E.default_type(np.array([1, None, 2.5], dtype=object)) == "continuous"
    assert E.default_type(np.array(["a", None, 2], dtype=object)) == "nominal"
    with pytest.raises(TypeError):
        E.default_type(np.array(["2020-01-01"], dtype="datetime64[D]"))


def test_mixed_object_categories_have_a_fixed_order():
    enc = E.ColumnEncoder("x", "nominal")
    col = np.array([2, "a", 1, "b", 2], dtype=object)
    enc.fit(col, E.isna(col), np.ones(5), 10)
    assert list(enc.categories) == [1, 2, "a", "b"]
    assert list(enc.transform(col)) == [1, 2, 0, 3, 1]


# --------------------------------------------------------------------------
# Whole encoder


def test_encoder_round_trip_numpy():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(size=200), rng.integers(0, 5, size=200)])
    enc = E.Encoder().fit(X, predictor_types=["continuous", "ordinal"])
    codes = enc.transform(X)
    assert codes.shape == (2, 200) and codes.dtype == np.uint16
    assert codes[1].max() == 4
    n_codes, kind, missing = enc.arrays()
    assert list(kind) == [1, 1] and list(missing) == [n_codes[0] - 2, 5]
    assert enc.feature_names == ["x0", "x1"]


def test_encoder_checks_feature_count():
    enc = E.Encoder().fit(np.zeros((5, 2)))
    with pytest.raises(ValueError, match="features"):
        enc.transform(np.zeros((5, 3)))


def test_predictor_types_by_name_and_unknown_name():
    X = np.zeros((4, 2))
    enc = E.Encoder().fit(X, predictor_types={"x1": "nominal"})
    assert [c.type for c in enc.columns] == ["continuous", "nominal"]
    with pytest.raises(ValueError, match="unknown"):
        E.Encoder().fit(X, predictor_types={"nope": "nominal"})
    with pytest.raises(ValueError, match="type"):
        E.Encoder().fit(X, predictor_types=["bad", None])


def test_binning_uses_only_kept_rows_and_frequency_weights():
    v = np.arange(10, dtype=float).reshape(-1, 1)
    mask = np.arange(10) < 5
    enc = E.Encoder().fit(v, freq=np.ones(10), row_mask=mask)
    assert enc.columns[0].cuts.max() == 4.0


# --------------------------------------------------------------------------
# Target, weights, usable rows


def test_encode_classes_sorted_and_missing():
    codes, classes = E.encode_classes(np.array(["no", "yes", None, "no"], dtype=object))
    assert list(classes) == ["no", "yes"] and list(codes) == [0, 1, -1, 0]
    codes, classes = E.encode_classes(np.array([3, 1, 3]))
    assert list(classes) == [1, 3] and list(codes) == [1, 0, 1]


def test_encode_values():
    assert np.isnan(E.encode_values(np.array([1.0, np.nan]))[1])
    with pytest.raises(TypeError):
        E.encode_values(np.array(["a"], dtype=object))


def test_usable_rows():
    y_missing = np.array([False, True, False, False, False])
    pred_missing = np.array([[False, False], [False, False], [True, True], [False, True], [False, False]])
    freq = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    keep = E.usable_rows(y_missing, pred_missing, freq, None)
    assert list(keep) == [True, False, False, True, False]


def test_numpy_paths_work_without_pandas(monkeypatch):
    # The library must work with numpy alone (pandas is optional).
    monkeypatch.setattr(E, "HAS_PANDAS", False)
    X = np.array([["a", 1.5, None], ["b", None, 2], [None, 3.0, 2]], dtype=object)
    enc = E.Encoder().fit(X)
    assert [c.type for c in enc.columns] == ["nominal", "continuous", "continuous"]
    codes = enc.transform(X)
    assert codes[0, 2] == enc.columns[0].missing_code
    assert codes[1, 1] == enc.columns[1].missing_code
    unseen = enc.transform(np.array([["zz", 1.5, 2]], dtype=object))
    assert unseen[0, 0] == enc.columns[0].unseen_code
