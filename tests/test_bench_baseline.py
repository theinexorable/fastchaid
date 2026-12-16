"""Section 12's comparison, re-run on fastchaid: fit and prediction time and
goodness of fit against scikit-learn on the synthetic loan data (100,000-row
test set; training on the first n rows). Run with ``pytest --benchmark``."""

import warnings

import numpy as np
import pytest
from conftest import bench_sizes, best_time, record

pytestmark = pytest.mark.benchmark

TEST_ROWS = 100_000
TASKS = {"clf": "default_12m", "reg": "lgd_pct", "risk": "risk_score"}


def scores(task, y, p):
    from sklearn.metrics import (brier_score_loss, log_loss, mean_absolute_error,
                                 mean_squared_error, r2_score, roc_auc_score)
    if task == "clf":
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return {"auc": roc_auc_score(y, p), "logloss": log_loss(y, p),
                "brier": brier_score_loss(y, p)}
    return {"r2": r2_score(y, p), "rmse": mean_squared_error(y, p) ** 0.5,
            "mae": mean_absolute_error(y, p)}


@pytest.mark.parametrize("n", bench_sizes())
@pytest.mark.parametrize("task", list(TASKS))
def test_baseline(loans, task, n):
    sklearn = pytest.importorskip("sklearn")  # noqa: F841
    from sklearn import ensemble as ske
    from sklearn import tree as skt

    import bench_data
    import fastchaid
    import fastchaid.ensemble as fce

    warnings.filterwarnings("ignore")
    X, types = bench_data.features(loans)
    y = loans[TASKS[task]].to_numpy()
    Xtr, Xte = X.iloc[:n], X.iloc[-TEST_ROWS:]
    ytr, yte = y[:n], y[-TEST_ROWS:]
    num = (lambda A: A.assign(**{c: A[c].cat.codes.replace(-1, np.nan).astype(float)
                                 for c in bench_data.NOMINAL}))
    Ntr, Nte = num(Xtr), num(Xte)
    clf = task == "clf"
    Single = fastchaid.CHAIDClassifier if clf else fastchaid.CHAIDRegressor
    Ens = fce.CHAIDClassifier if clf else fce.CHAIDRegressor
    spss = dict(predictor_types=types)
    pred = (lambda m, A: m.predict_proba(A)[:, 1]) if clf else (lambda m, A: m.predict(A))
    small = n <= 50_000

    models = [
        ("fastchaid CHAID tree, n_jobs=1", lambda: Single(n_jobs=1, **spss), Xtr, Xte),
        ("fastchaid CHAID tree, all cores", lambda: Single(**spss), Xtr, Xte),
        ("fastchaid Exhaustive CHAID tree", lambda: Single(method="exhaustive", **spss),
         Xtr, Xte),
        ("fastchaid bagging 10", lambda: Ens(**spss), Xtr, Xte),
        ("fastchaid boosting 10", lambda: Ens(ensemble="boosting", **spss), Xtr, Xte),
    ]
    # classifier: probabilities from averaging (soft voting), as in section 12;
    # the default "voting" rule gives vote shares, which rank rows poorly
    soft = dict(combining_rule="highest_mean_probability") if clf else {}
    if clf:
        models.append(("fastchaid bagging 10, highest mean probability",
                       lambda: Ens(**soft, **spss), Xtr, Xte))
    models.append(("fastchaid bagging 100 (max_features=sqrt, feature_scope=node"
                   + (", highest mean probability)" if clf else ")"),
                   lambda: Ens(max_features="sqrt", feature_scope="node", **soft, **spss),
                   Xtr, Xte))
    if small:
        models.append(("fastchaid bagging 100", lambda: Ens(n_estimators=100, **soft, **spss),
                       Xtr, Xte))
    DT = skt.DecisionTreeClassifier if clf else skt.DecisionTreeRegressor
    RF = ske.RandomForestClassifier if clf else ske.RandomForestRegressor
    HGB = ske.HistGradientBoostingClassifier if clf else ske.HistGradientBoostingRegressor
    models += [
        ("sklearn tree (depth 5, split 100, leaf 50)",
         lambda: DT(max_depth=5, min_samples_split=100, min_samples_leaf=50,
                    random_state=666), Ntr, Nte),
        ("sklearn tree, fully grown", lambda: DT(random_state=666), Ntr, Nte),
        ("sklearn HistGradientBoosting", lambda: HGB(categorical_features="from_dtype",
                                                     random_state=666), Xtr, Xte),
    ]
    if clf or small:
        models.append(("sklearn random forest 100, all cores",
                       lambda: RF(n_estimators=100, n_jobs=-1, random_state=666), Ntr, Nte))

    trees = {}
    for name, make, A, B in models:
        repeat = 3 if n <= 50_000 and "100" not in name else 1
        fit_s, model = best_time(lambda: make().fit(A, ytr), repeat)
        pred_s, p = best_time(lambda: pred(model, B), repeat)
        row = dict(benchmark="baseline", task=task, n=n, model=name, fit_s=round(fit_s, 4),
                   predict_s=round(pred_s, 4),
                   **{k: round(float(v), 5) for k, v in scores(task, yte, p).items()})
        if hasattr(model, "n_leaves") and name.startswith("fastchaid"):
            row["leaves"] = int(model.n_leaves)
        elif hasattr(model, "get_n_leaves"):
            row["leaves"] = int(model.get_n_leaves())
        record(**row)
        if name.startswith("fastchaid CHAID tree"):
            trees[name] = model
    # the threaded and sequential paths give the same tree on this data
    a, b = trees.values()
    np.testing.assert_array_equal(a.tree_.value, b.tree_.value)
    np.testing.assert_array_equal(a.tree_.map, b.tree_.map)
