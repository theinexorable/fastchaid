"""pandas input (design record, section 4a). Step 5: encoding; later steps add
fit / predict with pandas objects."""

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from fastchaid import _encode as E


def frame():
    return pd.DataFrame({
        "size": pd.Categorical(["S", "L", "M", None, "S"], categories=["S", "M", "L"], ordered=True),
        "colour": pd.Categorical(["red", "blue", "red", "green", None]),
        "name": pd.array(["a", "b", None, "a", "c"], dtype="string"),
        "count": pd.array([1, None, 3, 4, 5], dtype="Int64"),
        "flag": pd.array([True, False, None, True, False], dtype="boolean"),
        "value": [0.5, 1.5, np.nan, 2.5, 3.5],
    })


def test_default_types():
    enc = E.Encoder().fit(frame())
    assert [c.type for c in enc.columns] == ["ordinal", "nominal", "nominal", "continuous",
                                             "nominal", "continuous"]
    assert enc.feature_names == ["size", "colour", "name", "count", "flag", "value"]


def test_categorical_codes_keep_category_order():
    df = frame()
    enc = E.Encoder().fit(df)
    codes = enc.transform(df)
    size = enc.columns[0]
    assert list(size.categories) == ["S", "M", "L"]
    assert list(codes[0]) == [0, 2, 1, size.missing_code, 0]


def test_missing_values_of_every_kind():
    df = frame()
    enc = E.Encoder().fit(df)
    codes = enc.transform(df)
    missing = enc.missing_matrix(df)
    for j, col in enumerate(enc.columns):
        assert list(codes[j][missing[:, j]]) == [col.missing_code] * missing[:, j].sum()
    assert missing.sum(axis=0).tolist() == [1, 1, 1, 1, 1, 1]


def test_string_dtype_and_unseen_values():
    df = frame()
    enc = E.Encoder().fit(df)
    new = df.copy()
    new["name"] = pd.array(["zzz", "a", "b", "c", "a"], dtype="string")
    codes = enc.transform(new)
    name = enc.columns[2]
    assert list(codes[2]) == [name.unseen_code, 0, 1, 2, 0]


def test_column_names_must_match():
    enc = E.Encoder().fit(frame())
    with pytest.raises(ValueError, match="feature names"):
        enc.transform(frame().rename(columns={"value": "other"}))


def test_ordered_categorical_target_keeps_its_order():
    y = pd.Series(pd.Categorical(["low", "high", "mid", "low"], categories=["low", "mid", "high"],
                                 ordered=True))
    codes, classes = E.encode_classes(y, ordinal=True)
    assert list(classes) == ["low", "mid", "high"] and list(codes) == [0, 2, 1, 0]


def test_unordered_categorical_target_drops_unused_classes():
    y = pd.Series(pd.Categorical(["b", "a", None], categories=["a", "b", "c"]))
    codes, classes = E.encode_classes(y)
    assert list(classes) == ["a", "b"] and list(codes) == [1, 0, -1]


def test_datetime_column_is_rejected():
    with pytest.raises(TypeError, match="date"):
        E.Encoder().fit(pd.DataFrame({"d": pd.to_datetime(["2020-01-01", "2021-01-01"])}))
