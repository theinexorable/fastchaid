"""Values met only at prediction time: placement of new ordinal numbers and the
``warn_unseen`` warning."""

import pickle
import warnings

import numpy as np
import pytest

import fastchaid
import fastchaid.ensemble as fce

pd = pytest.importorskip("pandas")

MODELS = {
    "CHAIDClassifier": lambda **k: fastchaid.CHAIDClassifier(**k),
    "CHAIDRegressor": lambda **k: fastchaid.CHAIDRegressor(**k),
    "ensemble.CHAIDClassifier-bagging": lambda **k: fce.CHAIDClassifier(n_estimators=3, **k),
    "ensemble.CHAIDClassifier-boosting": lambda **k: fce.CHAIDClassifier(
        ensemble="boosting", n_estimators=3, **k),
    "ensemble.CHAIDRegressor-bagging": lambda **k: fce.CHAIDRegressor(n_estimators=3, **k),
    "ensemble.CHAIDRegressor-boosting": lambda **k: fce.CHAIDRegressor(
        ensemble="boosting", n_estimators=3, **k),
}
every_model = pytest.mark.parametrize("make", MODELS.values(), ids=MODELS.keys())


def ordinal_data(n=4000):
    rng = np.random.default_rng(0)
    x = rng.choice([1, 2, 4, 5], n)
    return pd.DataFrame({"o": x}), (rng.random(n) < x / 6).astype(int)


def quiet(fn, *args):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return fn(*args)


@every_model
@pytest.mark.parametrize("as_array", [False, True])
def test_new_ordinal_numbers_go_with_their_lower_neighbour(make, as_array):
    X, y = ordinal_data()
    model = make(predictor_types=["ordinal"]).fit(X.to_numpy() if as_array else X, y)
    new, same = [[3], [-7], [9], [4.5], [np.inf], [-np.inf]], [[2], [1], [5], [4], [5], [1]]
    if not as_array:
        new, same = pd.DataFrame(new, columns=["o"]), pd.DataFrame(same, columns=["o"])
    assert np.array_equal(quiet(model.predict, new), model.predict(same))
    assert np.array_equal(quiet(model.apply, new), model.apply(same))


def test_new_ordinal_number_next_to_text():
    X, y = ordinal_data()
    model = fastchaid.CHAIDClassifier(predictor_types=["ordinal"]).fit(X, y)
    mixed = pd.DataFrame({"o": pd.Series([3, "abc", None, 2], dtype=object)})
    with pytest.warns(UserWarning, match=r"'o' \(2 rows, e.g. 'abc'\)"):
        nodes = model.apply(mixed)
    assert nodes[0] == nodes[3] != 0 and nodes[1] == nodes[2] == 0


def test_declared_order_and_nominal_numbers_are_not_placed_by_value():
    X, y = ordinal_data()
    declared = pd.CategoricalDtype([5, 4, 2, 1], ordered=True)
    model = fastchaid.CHAIDClassifier().fit(X.astype(declared), y)
    with pytest.warns(UserWarning, match="e.g. 3"):
        assert model.apply(pd.DataFrame({"o": [3]}))[0] == 0
    model = fastchaid.CHAIDClassifier(predictor_types=["nominal"]).fit(X, y)
    with pytest.warns(UserWarning, match="e.g. 3"):
        assert model.apply(pd.DataFrame({"o": [3]}))[0] == 0


def nominal_data(n=2000):
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"g": rng.choice(list("AB"), n), "noise": rng.choice(list("XY"), n)})
    return X, (X["g"] == "A").astype(int)


@every_model
def test_warning_names_predictor_rows_and_example(make):
    X, y = nominal_data()
    model = pickle.loads(pickle.dumps(make().fit(X, y)))
    quiet(model.predict, X)
    new = X.head(4).assign(g=["A", "Z", "Z", None])
    with pytest.warns(UserWarning, match=r"'g' \(3 rows, e.g. 'Z'\)") as caught:
        model.predict(new)
    assert len(caught) == 1 and caught[0].filename == __file__
    with pytest.warns(UserWarning, match=r"'g' \(1 row, missing\)"):
        model.predict(X.head(2).assign(g=["A", None]))
    quiet(model.set_params(warn_unseen=False).predict, new)


def test_no_warning_for_predictors_the_tree_does_not_use():
    X, y = nominal_data()
    model = fastchaid.CHAIDClassifier().fit(X, y)
    assert set(model.tree_.feature) == {0, -1}
    quiet(model.predict, X.head(2).assign(noise="new"))


def test_no_warning_when_missing_values_were_in_training():
    X, y = nominal_data()
    X.loc[X.index[:200], "g"] = None
    model = fastchaid.CHAIDClassifier().fit(X, y)
    quiet(model.predict, X)


def test_declared_nominal_category_without_training_data_warns():
    X, y = nominal_data()
    dtype = pd.CategoricalDtype(["A", "B", "C"])
    model = fastchaid.CHAIDClassifier().fit(X.astype({"g": dtype}), y)
    with pytest.warns(UserWarning, match=r"'g' \(1 row, e.g. 'C'\)"):
        nodes = model.apply(X.head(1).assign(g="C").astype({"g": dtype}))
    assert nodes[0] == 0


@every_model
def test_warn_unseen_must_be_a_boolean(make):
    X, y = nominal_data()
    with pytest.raises(TypeError, match="warn_unseen"):
        make(warn_unseen="yes").fit(X, y)
