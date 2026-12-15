"""The fitted tree (_tree.py): values per node and readable exports."""

import pickle

import numpy as np
import pytest

from fastchaid import _encode as Enc
from fastchaid import _tree as T
from fastchaid._native import _entry as E


def fit_small(target="nominal"):
    rng = np.random.default_rng(7)
    n = 3000
    age = rng.uniform(18, 80, n)
    region = rng.choice(np.array(["north", "south", "east", "west"], dtype=object), n)
    age[rng.random(n) < 0.05] = np.nan
    X = np.empty((n, 2), dtype=object)
    X[:, 0] = age
    X[:, 1] = region
    enc = Enc.Encoder().fit(X, predictor_types=["continuous", "nominal"])
    codes = enc.transform(X)
    n_codes, kind, miss = enc.arrays()
    signal = (np.nan_to_num(age, nan=30) > 50) * 1.0 + (region == "south") * 1.0
    if target == "continuous":
        y = signal + rng.normal(0, 0.5, n)
        gs = E.GrowSettings(target="continuous")
    else:
        y = (signal + rng.normal(0, 0.7, n) > 1).astype(np.int32)
        gs = E.GrowSettings(n_classes=2)
    arrays = E.grow_tree(codes, n_codes, kind, miss, y, None, None, np.arange(n), gs)
    return T.Tree(arrays, target, 2), enc, arrays, codes


def test_split_fields_match_the_compiled_module():
    assert T.SPLIT_FIELDS == E.SPLIT_FIELDS
    assert T.LEAF_REASONS == E.LEAF_REASONS


def test_values_and_shape():
    tree, enc, arrays, codes = fit_small()
    assert tree.node_count == len(arrays["feature"]) > 3
    assert tree.n_leaves == (tree.feature < 0).sum()
    np.testing.assert_allclose(tree.proba.sum(axis=1), 1.0)
    assert tree.n_node_samples[0] == 3000
    for i in np.flatnonzero(tree.feature >= 0):
        kids = list(tree.children(i))
        assert tree.n_node_samples[kids].sum() == pytest.approx(tree.n_node_samples[i])
        np.testing.assert_allclose(tree.class_counts[kids].sum(axis=0), tree.class_counts[i])


def test_exports():
    tree, enc, arrays, codes = fit_small()
    text = tree.to_text(enc.columns, classes=["no", "yes"])
    assert text.splitlines()[0].startswith("root: node 0, n=3000")
    assert "split on" in text
    rules = tree.to_rules(enc.columns, classes=["no", "yes"])
    assert len(rules) == tree.n_leaves
    assert all(r.startswith("IF ") and " THEN " in r for r in rules)
    joined = "\n".join(rules)
    assert "column_0" in joined or "x0" in joined or "age" in joined or "<=" in joined


def test_frame():
    pd = pytest.importorskip("pandas")
    tree, enc, arrays, codes = fit_small()
    df = tree.to_frame(enc.columns, classes=["no", "yes"])
    assert len(df) == tree.node_count
    assert set(df["prediction"]) <= {"no", "yes"}
    assert df.loc[0, "condition"] == ""
    assert df["leaf_reason"].iloc[0] == "split"


def test_regression_tree():
    tree, enc, arrays, codes = fit_small("continuous")
    assert tree.node_count > 1
    assert tree.mean[0] == pytest.approx(arrays["value"][0, 1])
    assert "mean=" in tree.to_text(enc.columns)


def test_pickle():
    tree, enc, arrays, codes = fit_small()
    back = pickle.loads(pickle.dumps(tree))
    np.testing.assert_array_equal(back.map, tree.map)
    assert back.to_text(enc.columns) == tree.to_text(enc.columns)


class Col:
    def __init__(self, type, cuts=None, cats=None):
        self.name, self.type, self.cuts, self._cats = "x", type, cuts, cats
        self.n_categories = len(cuts) if cuts is not None else len(cats)
        self.n_codes = self.n_categories + 2

    def labels(self):
        return list(self._cats)


def test_describe():
    c = Col("continuous", cuts=[1.0, 2.0, 3.0, 4.0])
    assert T.describe(c, [0, 1]) == "x <= 2"
    assert T.describe(c, [2, 3]) == "x > 2"
    assert T.describe(c, [1, 2]) == "1 < x <= 3"
    assert T.describe(c, [0, 3]) == "x <= 1 OR x > 3"
    assert T.describe(c, [1, 4]) == "1 < x <= 2 OR x is missing"
    assert T.describe(c, [0, 1, 2, 3]) == "x is not missing"
    n = Col("nominal", cats=["a", "b", "c"])
    assert T.describe(n, [1]) == "x = b"
    assert T.describe(n, [0, 2, 3]) == "x in {a, c} OR x is missing"


def test_rules_bracket_alternatives():
    tree, enc, arrays, codes = fit_small()
    for rule in tree.to_rules(enc.columns):
        lhs = rule[3:rule.index(" THEN ")]
        for part in lhs.split(" AND "):
            assert " OR " not in part or (part.startswith("(") and part.endswith(")"))
