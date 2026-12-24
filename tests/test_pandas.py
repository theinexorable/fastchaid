"""pandas input (design record, section 4a). Step 5: encoding; later steps add
fit / predict with pandas objects."""

import pickle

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
    with pytest.raises(ValueError, match="feature names.*Missing: 'value'.*in fit: 'other'"):
        enc.transform(frame().rename(columns={"value": "other"}))


def test_columns_are_matched_by_name():
    df = frame()
    enc = E.Encoder().fit(df)
    assert np.array_equal(enc.transform(df[list(reversed(df.columns))]), enc.transform(df))


def test_duplicated_column_names_are_an_error():
    df = frame()
    twice = pd.concat([df, df[["value"]]], axis=1)
    with pytest.raises(ValueError, match="duplicated column names.*'value'"):
        E.Encoder().fit(twice)
    with pytest.raises(ValueError, match="duplicated column names.*'value'"):
        E.Encoder().fit(df).transform(twice)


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


# ---------------------------------------------------------------------------
# End to end through the estimators (build step 8)


def estimator_frame(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "size": pd.Categorical(rng.choice(["S", "M", "L"], n), categories=["S", "M", "L"],
                               ordered=True),
        "region": pd.Series(rng.choice(["n", "s", "e"], n), dtype="string"),
        "count": pd.array(rng.integers(0, 6, n), dtype="Int64"),
        "flag": pd.array(rng.random(n) < 0.5, dtype="boolean"),
        "amount": rng.normal(size=n),
    }, index=pd.RangeIndex(1000, 1000 + n))
    df.loc[df.index[:40], "count"] = pd.NA
    df.loc[df.index[40:80], "region"] = pd.NA
    z = (df["size"] == "L") * 1.0 + (df["region"] == "s").fillna(False) * 1.0 \
        + df["amount"] * 0.5 + rng.normal(0, 0.5, n)
    return df, (z > 1).map({True: "yes", False: "no"})


def test_estimator_with_a_dataframe():
    from fastchaid import CHAIDClassifier, CHAIDRegressor

    X, y = estimator_frame()
    clf = CHAIDClassifier().fit(X, y)
    assert list(clf.feature_names_in_) == list(X.columns)
    assert [c.type for c in clf.encoder_.columns] == ["ordinal", "nominal", "continuous",
                                                     "nominal", "continuous"]
    assert clf.score(X, y) > 0.7
    out = clf.set_output(transform="pandas").predict_proba(X)
    assert isinstance(out, pd.DataFrame) and list(out.columns) == ["no", "yes"]
    assert out.index.equals(X.index)
    pred = clf.predict(X)
    assert isinstance(pred, pd.Series) and pred.index.equals(X.index)
    frame_ = clf.to_frame()
    assert len(frame_) == clf.node_count
    with pytest.warns(UserWarning, match="feature names"):
        clf.predict(X.to_numpy())
    reg = CHAIDRegressor().fit(X, X["amount"] * 2)
    assert reg.score(X, X["amount"] * 2) > 0.8


def all_estimators():
    import fastchaid
    import fastchaid.ensemble as fce

    return [
        pytest.param(fastchaid.CHAIDClassifier(), id="CHAIDClassifier"),
        pytest.param(fastchaid.CHAIDRegressor(), id="CHAIDRegressor"),
        pytest.param(fce.CHAIDClassifier(n_estimators=3), id="ensemble.CHAIDClassifier-bagging"),
        pytest.param(fce.CHAIDClassifier(ensemble="boosting", n_estimators=3),
                     id="ensemble.CHAIDClassifier-boosting"),
        pytest.param(fce.CHAIDRegressor(n_estimators=3), id="ensemble.CHAIDRegressor-bagging"),
        pytest.param(fce.CHAIDRegressor(ensemble="boosting", n_estimators=3),
                     id="ensemble.CHAIDRegressor-boosting"),
    ]


def two_columns(model, n=1000):
    """Two columns of the same type; the target depends on the first only."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.integers(0, 2, n), "b": rng.integers(0, 2, n)}, dtype=float)
    y = X["a"] if "Regressor" in type(model).__name__ else X["a"].astype(int)
    return X, y


@pytest.mark.parametrize("model", all_estimators())
def test_dataframe_columns_are_matched_by_name(model):
    X, y = two_columns(model)
    model.fit(X, y)
    swapped = X[["b", "a"]]
    for method in ("predict", "predict_proba", "predict_confidence", "apply"):
        if hasattr(model, method):
            assert np.array_equal(getattr(model, method)(swapped), getattr(model, method)(X))
    assert model.score(swapped, y) == model.score(X, y) > 0.99


LABELS = {
    "numbers": [0, 1],
    "floats and NaN": [0.5, np.nan],
    "number and text": [1, "1"],
    "dates": list(pd.to_datetime(["2026-01-01", "2026-02-01"])),
    "MultiIndex": pd.MultiIndex.from_tuples([("x", 1), ("x", 2)]),
    "categorical": pd.CategoricalIndex(["p", "q"]),
}


@pytest.mark.parametrize("labels", LABELS.values(), ids=LABELS.keys())
@pytest.mark.parametrize("model", all_estimators())
def test_column_labels_of_any_type_are_matched(model, labels):
    X, y = two_columns(model)
    X.columns = labels
    model.fit(X, y)
    model = pickle.loads(pickle.dumps(model))
    swapped = X.iloc[:, [1, 0]]
    assert np.array_equal(model.predict(swapped), model.predict(X))
    assert model.score(swapped, y) > 0.99
    with pytest.raises(ValueError, match="feature names.*Missing"):
        model.predict(X.iloc[:, [0]])
    with pytest.raises(ValueError, match="feature names.*Not seen in fit: 'other'"):
        model.predict(X.set_axis([X.columns[0], "other"], axis=1))
    with pytest.raises(ValueError, match="duplicated column names"):
        model.predict(X.iloc[:, [0, 1, 0]])


def saved_by_0_1_0(model):
    """The model as 0.1.0 pickled it: without the attributes added in 0.1.1."""
    for name in ("column_labels", "seen"):
        del model.encoder_.__dict__[name]
    for column in model.encoder_.columns:
        column.__dict__.pop("_by_value", None)
    del model.__dict__["warn_unseen"]
    return pickle.loads(pickle.dumps(model))


@pytest.mark.parametrize("model", all_estimators())
def test_model_saved_by_0_1_0(model):
    X, y = two_columns(model)
    expected = model.fit(X, y).predict(X)
    old = saved_by_0_1_0(model)
    assert np.array_equal(old.predict(X[["b", "a"]]), expected)


@pytest.mark.parametrize("model", all_estimators())
def test_model_saved_by_0_1_0_with_ambiguous_names(model):
    X, y = two_columns(model)
    X.columns = [1, "1"]
    expected = model.fit(X, y).predict(X)
    old = saved_by_0_1_0(model)
    with pytest.raises(ValueError, match="saved by fastchaid 0.1.0.*'1'.*Refit"):
        old.predict(X)
    assert np.array_equal(old.predict(X.to_numpy()), expected)


def test_numbers_and_text_are_different_names():
    X, y = two_columns(None)
    X.columns = [0, 1]
    enc = E.Encoder().fit(X)
    with pytest.raises(ValueError, match="Missing: 0, 1. Not seen in fit: '0', '1'"):
        enc.transform(X.set_axis(["0", "1"], axis=1))


@pytest.mark.parametrize("model", all_estimators())
def test_array_columns_are_read_by_position(model):
    X, y = two_columns(model)
    swapped = X[["b", "a"]]
    # fitted on an array: no names to check, so the second column is read as the first
    model.fit(X.to_numpy(), y)
    expected = model.predict(X.to_numpy())
    assert np.mean(model.predict(swapped.to_numpy()) == expected) < 0.7
    # fitted on a DataFrame: the same, with a warning
    model.fit(X, y)
    with pytest.warns(UserWarning, match="does not have valid feature names"):
        assert np.mean(model.predict(swapped.to_numpy()) == expected) < 0.7


@pytest.mark.parametrize("model", all_estimators())
def test_wrong_or_duplicated_column_names(model):
    X, y = two_columns(model)
    model.fit(X, y)
    with pytest.raises(ValueError, match="feature names.*Missing: 'b'"):
        model.predict(X[["a"]])
    with pytest.raises(ValueError, match="feature names.*Not seen in fit: 'c'"):
        model.predict(X.assign(c=0.0))
    with pytest.raises(ValueError, match="duplicated column names.*'a'"):
        model.predict(X[["a", "b", "a"]])
    with pytest.raises(ValueError, match="duplicated column names.*'a'"):
        model.fit(X[["a", "b", "a"]], y)


def test_ordered_categorical_target():
    from fastchaid import CHAIDClassifier

    X, y = estimator_frame(seed=1)
    yo = pd.Series(pd.Categorical(np.where(X["amount"] > 0.5, "hi",
                                           np.where(X["amount"] > -0.5, "mid", "lo")),
                                  categories=["lo", "mid", "hi"], ordered=True))
    clf = CHAIDClassifier(target="ordinal").fit(X, yo)
    assert list(clf.classes_) == ["lo", "mid", "hi"]
