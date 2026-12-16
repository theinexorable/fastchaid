"""Build step 4: merging one predictor's categories (_merge), checked against
the pure-Python reference implementation (tests/reference.py) on many random
tables, and on hand-made cases for each rule."""

import math

import numpy as np
import pytest

import reference as R
from fastchaid._native import _merge as M


def compare(seed, **kw):
    got = M._test_merge(**kw)
    ref = R.merge_predictor(**kw)
    assert got["group_of"] == ref["group_of"], (seed, kw.get("predictor"), got, ref)
    assert got["n_groups"] == ref["n_groups"]
    assert got["n_categories"] == ref["n_categories"]
    assert got["logp"] == pytest.approx(ref["logp"], rel=1e-9, abs=1e-12)
    assert got["adj_logp"] == pytest.approx(ref["adj_logp"], rel=1e-9, abs=1e-12)
    return got


def structured_counts(rng, K, J, base=3):
    """Rows drawn from a few base distributions, so some categories are alike."""
    profiles = rng.dirichlet(np.ones(J) * 2, size=base)
    which = rng.integers(0, base, size=K)
    sizes = rng.integers(20, 200, size=K)
    n = np.array([rng.multinomial(sizes[k], profiles[which[k]]) for k in range(K)], float)
    return n


def cases(target):
    for seed in range(40):
        rng = np.random.default_rng(seed)
        K = int(rng.integers(3, 9))
        predictor = "ordinal" if seed % 2 else "nominal"
        missing = K - 1 if (predictor == "ordinal" and seed % 4 == 1) else -1
        yield seed, rng, K, predictor, missing


SETTINGS = [
    dict(method="chaid", compat="kass"),
    dict(method="chaid", compat="spss"),
    dict(method="chaid", compat="kass", resplit=True),
    dict(method="chaid", compat="spss", resplit=True),
    dict(method="chaid", compat="spss", min_child=150.0),
    dict(method="exhaustive", compat="kass"),
    dict(method="exhaustive", compat="spss", min_child=120.0),
]


@pytest.mark.parametrize("settings", SETTINGS, ids=lambda s: "-".join(f"{k}={v}" for k, v in s.items()))
def test_nominal_target_against_reference(settings):
    for seed, rng, K, predictor, missing in cases("nominal"):
        J = int(rng.integers(2, 5))
        n = structured_counts(rng, K, J)
        chi2 = "pearson" if seed % 3 else "lr"
        compare(seed, n=n, predictor=predictor, missing_code=missing, chi2=chi2,
                df_cols=J, **settings)


@pytest.mark.parametrize("settings", SETTINGS[:2] + SETTINGS[5:6], ids=["chaid-kass", "chaid-spss", "exh-kass"])
def test_nominal_target_with_case_weights(settings):
    for seed, rng, K, predictor, missing in cases("nominal"):
        J = int(rng.integers(2, 4))
        n = structured_counts(rng, K, J)
        w = n * rng.uniform(0.5, 2.0, size=n.shape)
        compare(seed, n=n, w=w, predictor=predictor, missing_code=missing, df_cols=J,
                **settings)


@pytest.mark.parametrize("settings", SETTINGS[:2] + SETTINGS[4:6], ids=["chaid-kass", "chaid-spss", "chaid-minchild", "exh-kass"])
def test_ordinal_target_against_reference(settings):
    for seed, rng, K, predictor, missing in cases("ordinal"):
        J = int(rng.integers(3, 5))
        n = structured_counts(rng, K, J)
        compare(seed, n=n, predictor=predictor, missing_code=missing, target="ordinal",
                scores=list(np.cumsum(rng.uniform(0.5, 2, size=J))), **settings)


def continuous_data(rng, K):
    centres = rng.normal(0, 1, size=3)[rng.integers(0, 3, size=K)]
    W, mean, M2, N = [], [], [], []
    for k in range(K):
        y = rng.normal(centres[k], 1.0, size=int(rng.integers(10, 80)))
        W.append(len(y)); mean.append(y.mean()); M2.append(((y - y.mean()) ** 2).sum()); N.append(len(y))
    return [np.array(v, float) for v in (W, mean, M2, N)]


@pytest.mark.parametrize("settings", SETTINGS, ids=lambda s: "-".join(f"{k}={v}" for k, v in s.items()))
def test_continuous_target_against_reference(settings):
    for seed, rng, K, predictor, missing in cases("continuous"):
        W, mean, M2, N = continuous_data(rng, K)
        settings = dict(settings)
        if "min_child" in settings:
            settings["min_child"] = 60.0
        compare(seed, W=W, mean=mean, M2=M2, N=N, predictor=predictor,
                missing_code=missing, target="continuous", **settings)


# --------------------------------------------------------------------------
# Hand-made cases


def test_identical_categories_merge_into_one_split_impossible():
    n = np.array([[10, 20], [20, 40], [30, 60]], float)
    res = M._test_merge(n)
    # merging stops at two groups (SPSS step 1); they do not differ
    assert res["n_groups"] == 2 and math.exp(res["logp"]) > 0.9


def test_alpha_merge_one_prevents_merging():
    n = np.array([[10, 20], [20, 40], [30, 60], [5, 50]], float)
    res = M._test_merge(n, alpha_merge=1.0)
    assert res["n_groups"] == 4


def test_ordinal_merges_only_adjacent():
    # categories 0 and 2 are alike, 1 differs: ordinal cannot join 0 with 2
    n = np.array([[50, 10], [10, 50], [50, 10], [48, 12]], float)
    nom = M._test_merge(n, predictor="nominal")
    ordi = M._test_merge(n, predictor="ordinal")
    assert nom["group_of"][0] == nom["group_of"][2]
    assert ordi["group_of"][0] != ordi["group_of"][2]
    assert ordi["group_of"][2] == ordi["group_of"][3]


def test_floating_category_may_join_any_group_under_kass():
    # missing (code 3) resembles category 0, which is not adjacent to it
    n = np.array([[50, 10], [10, 50], [12, 48], [49, 11]], float)
    res = M._test_merge(n, predictor="ordinal", missing_code=3, compat="kass")
    assert res["group_of"][3] == res["group_of"][0]


def test_spss_missing_joined_or_separate():
    n = np.array([[50, 10], [10, 50], [12, 48], [49, 11]], float)
    res = M._test_merge(n, predictor="ordinal", missing_code=3, compat="spss")
    assert res["group_of"][3] == res["group_of"][0]          # joining is better here
    n2 = np.array([[50, 10], [10, 50], [12, 48], [30, 30]], float)
    res2 = M._test_merge(n2, predictor="ordinal", missing_code=3, compat="spss")
    ref2 = R.merge_predictor(n=n2, predictor="ordinal", missing_code=3, compat="spss")
    assert res2["group_of"] == ref2["group_of"]


def test_min_child_merges_small_groups():
    n = np.array([[100, 20], [20, 100], [3, 1]], float)       # last category has 4 records
    res = M._test_merge(n, min_child=50.0)
    assert res["n_groups"] == 2
    assert res["group_of"][2] == res["group_of"][0]          # most similar to category 0


def test_resplit_separates_a_bad_merge():
    # Merging pulls in an odd category; Kass step 3 splits it back out.
    n = np.array([[40, 40], [42, 38], [38, 42], [44, 36]], float)
    res = M._test_merge(n, resplit=True)
    ref = R.merge_predictor(n=n, resplit=True)
    assert res["group_of"] == ref["group_of"]


def test_exhaustive_finds_smallest_p_in_merge_sequence():
    rng = np.random.default_rng(5)
    n = structured_counts(rng, 6, 3)
    ex = M._test_merge(n, method="exhaustive")
    ch = M._test_merge(n, method="chaid")
    assert ex["logp"] <= ch["logp"] + 1e-12 or ex["n_groups"] != ch["n_groups"]


def test_exhaustive_bonferroni_compiled():
    # merged (two groups) and unmerged (every category its own group) cases
    merged = np.array([[50, 10], [52, 9], [10, 50], [11, 49], [48, 12]], float)
    apart = np.array([[50, 10], [10, 50], [30, 30], [45, 15], [20, 40]], float)
    for predictor, mult in [("nominal", 5 * 24 / 6), ("ordinal", 5 * 4 / 2)]:
        res = M._test_merge(merged, predictor=predictor, method="exhaustive")
        assert res["n_groups"] < res["n_categories"]
        assert math.exp(res["log_bonferroni"]) == pytest.approx(mult)
        res = M._test_merge(apart, predictor=predictor, method="exhaustive")
        if res["n_groups"] == res["n_categories"]:
            assert res["log_bonferroni"] == 0.0


def test_codes_without_data_get_no_group():
    n = np.array([[50, 10], [0, 0], [10, 50], [0, 0]], float)
    res = M._test_merge(n)
    assert res["group_of"][1] == -1 and res["group_of"][3] == -1
    assert res["n_categories"] == 2


def test_heuristic_split_for_large_nominal_compound():
    rng = np.random.default_rng(7)
    n = structured_counts(rng, 16, 2, base=2)
    res = M._test_merge(n, resplit=True, exact_split_limit=4)
    assert res["n_groups"] >= 2                               # runs, terminates


# Exhaustive CHAID multipliers as IBM SPSS computes them, measured for
# c = 2..12 in SPSS 27 and 32 by the openCHAID R package (0.2.0,
# bonferroni_multiplier(method = "exhaustive")).
SPSS_EXHAUSTIVE = {"nominal": lambda c: c * (c * c - 1) // 6,
                   "ordinal": lambda c: c * (c - 1) // 2,
                   "floating": lambda c: c * (c - 1) // 2}


@pytest.mark.parametrize("kind", ["nominal", "ordinal", "floating"])
def test_exhaustive_multiplier_matches_spss(kind):
    import math
    import reference as R
    ctx = {"predictor": "nominal" if kind == "nominal" else "ordinal",
           "missing": 0 if kind == "floating" else None, "method": "exhaustive"}
    for c in range(2, 13):
        for r in range(1, c):
            assert math.exp(R.log_bonferroni(ctx, c, r)) == pytest.approx(SPSS_EXHAUSTIVE[kind](c))
        assert R.log_bonferroni(ctx, c, c) == 0.0        # nothing merged
    assert SPSS_EXHAUSTIVE["nominal"](5) == 20           # openCHAID's documented example
