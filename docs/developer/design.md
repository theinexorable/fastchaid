# fastchaid: design decisions

Running record of decisions for the new CHAID library, **fastchaid** (restart of 10 Dec 2026), for the future documentation. Each entry gives the decision, the reason, and its status.

Status: a section with a "Last changed" date is confirmed by the project owner, except parts marked **Proposed** or **Open**; other sections without a label record background, measurements or how something was built. "Last changed" is the last edit of the section's content, not necessarily a new decision. **Proposed** = suggested, not yet explicitly confirmed · **Open** = still to decide.

---

## 1. Purpose
*(Last changed: 16 Dec 2026)*

A **reusable library**: an installable, documented Python package for use in other projects. It provides single CHAID trees and, from the first version, ensembles of CHAID trees: bagging (with optional random predictor subsets) and boosting (section 10).

## 1a. Name
*(Last changed: 10 Dec 2026)*

- **Distribution and import name: `fastchaid`** (`pip install fastchaid`, `import fastchaid`). The name signals the compiled backend.
- Checked on 10 Dec 2026: `fastchaid`, `fast-chaid` and `fast_chaid` are all free on PyPI.
- Why not `chaid`: the existing PyPI package `CHAID` (Rambatino) already owns the name (PyPI names ignore case). Its import folder `CHAID` would also collide with a `chaid` folder on case-insensitive file systems (Windows, macOS).
- Repository layout: see section 9.

## 1b. Supported Python versions
*(Last changed: 14 Dec 2026)*

- **Python 3.12 and newer.** Wheels for 3.12, 3.13 and 3.14, plus 3.15 once it is final; free-threaded builds from 3.13t.
- 3.11 dropped: security-fixes-only until Oct 2027, and one fewer wheel per platform.
- Notes: on 3.12, `n_jobs=-1` uses `os.cpu_count()` (`os.process_cpu_count()` exists from 3.13).

## 2. Algorithms
*(Last changed: 23 Dec 2026)*

The **full SPSS-style family**:
- CHAID following **Kass (1980)**. Where the paper and the IBM SPSS Modeler guide differ in the *algorithm*, the paper takes priority by default; an SPSS-compatibility switch is available (section 3c). Default parameter values follow SPSS (section 3b).
- Exhaustive CHAID (Biggs, de Ville & Suen, 1991).
- Nominal, ordinal (Goodman row effects) and continuous (ANOVA F) targets.
- Case and frequency weights, and binning of continuous predictors (SPSS guide).
- Ensembles of CHAID trees: bagging (with optional random predictor subsets, drawn once per tree, giving random subspace ensembles, or at every split) and boosting (AdaBoost / SAMME), as in the SPSS guide's Ensembles chapter (section 10).
- Predictor importance (section 11): **chi-square importance (CSI)** as `feature_importances_` (alias `feature_importance`), and an **exact variance-based importance** as `predictor_importance` (no Monte Carlo sampling; section 11.2).

Methods are "CHAID" and "Exhaustive CHAID". There is no separate "kass" method.

**Statistical tests (build step 2, 15 Dec 2026), as in the SPSS Modeler Algorithms Guide, "CHAID Algorithms", "Statistical Tests Used":**
- Nominal target: Pearson X² or likelihood-ratio G² on the predictor-by-target table of frequency-weighted counts; expected frequencies n_i. n_.j / n.. without case weights, and with case weights m_ij = α_i β_j / w̄_ij (w̄_ij = the cell's average case weight) from the guide's iterative procedure (stop when no expected frequency changes by `epsilon` or more, or after `max_iter` iterations). df = (rows with data − 1) × (target categories − 1).
- Ordinal target: H² = 2 Σ m̂̂ ln(m̂̂ / m̂) between Goodman's row-effects model and independence, df = rows with data − 1; target scores default to 1, 2, ..., J.
- Continuous target: one-way ANOVA F with means weighted by case × frequency weights and df2 = (sum of frequency weights) − groups; computed from per-category weighted count, mean and sum of squared deviations, which combine exactly when categories merge.
- Two points the guide leaves open, decided here: (1) the guide's row-effects step 2 prints n_.j in the numerator of α_i, but its own right-hand side (α_i n_i. / Σ_j m_ij) shows n_i. is meant, which is used; (2) an empty cell has no average case weight, so the table's overall average w.. / n.. is used, which makes equal case weights give exactly the unweighted expected frequencies.
- Checked against scipy and against independent maximum-likelihood fits of the same Poisson log-linear models: with a tight tolerance the guide's iterations reach those fits to about 1e-9 or better.

**Merging rules (build step 4, 15 Dec 2026): Proposed where the sources are silent or differ** (implemented in `_native/_merge.pyx`, checked against the pure-Python reference in `tests/reference.py`):
- Merging stops at two groups (SPSS step 1); Kass would merge two alike categories into one, but then the predictor could not split anyway.
- Kass step 3 (re-splitting, off by default): under `compat="kass"` every compound group of 3 or more categories is checked after each merge (Kass's wording), under `compat="spss"` only the newly formed one (SPSS step 4). A nominal compound is split exactly over all binary splits up to 12 categories (`exact_split_limit`), above that only between categories ordered by their share of the node's most frequent class (continuous target: by mean).
- Missing category of an ordinal predictor: under `"kass"` it may join any group during merging (Kass's floating category); under `"spss"` it is set aside, then joined to its most similar group or kept separate, whichever gives the smaller **adjusted** p-value (the guide says "p-value"; the two options have different numbers of groups, so the adjusted one is compared).
- Groups smaller than `min_child` (sum of frequency weights) are merged, smallest first, with their most similar eligible group (SPSS step 6; adjacent for ordinal predictors, any for the missing-only group).
- Exhaustive CHAID: the merge sequence runs down to two groups, and the grouping with the smallest unadjusted p-value is kept (SPSS guide). Its Bonferroni multiplier (corrected 16 Dec 2026) is what IBM SPSS computes: nominal c(c²-1)/6, ordinal and floating c(c-1)/2, and 1 when no categories are merged. Source: the openCHAID R package (0.2.0, `bonferroni_multiplier`), which measured these multipliers for c = 2..12 in SPSS 27 and 32 and notes that the nominal formula printed in IBM's algorithms documentation, c(c²-1)/2, is three times larger than what SPSS computes. Before the correction fastchaid used the floating multiplier (c-1)² and applied the multipliers also when nothing was merged; nominal and ordinal values were already right.
- Ties (equal p-values) go to the pair of lowest group positions, so results are deterministic.
- Kass's Table 2 is reproduced: {1960, 1961} and {1962, 1963}, X² = 13.7 on 3 df, Bonferroni multiplier 7, adjusted p about 0.023 (Kass: 0.024).
- Speed: about 15-20 us per predictor per node for 10-12 categories, 130 us for 40 (nominal target).

**Tree growing (build step 6, 15 Dec 2026): Proposed where the sources are silent** (implemented in `_native/_grow.pyx`, checked against the pure-Python reference grower in `tests/reference.py`):
- Kass step 4: the predictor with the smallest Bonferroni-adjusted p-value splits the node if that p-value is at most `alpha_split`. Equal adjusted p-values: the smaller unadjusted p-value wins, then the lower predictor position.
- A node is not split when it is at `max_depth`, has fewer rows (sum of frequency weights) than `min_parent`, is pure (one class; continuous target: no variation), or no predictor gives two groups; child sizes are enforced by the merging step (`min_child`). The reason is stored per node.
- Nodes are grown breadth first (node numbers are breadth-first numbers). A split that would take the tree past `max_nodes` is not made, and growing continues with the next node; growing level by level in parallel (step 7) gives the same tree.
- Routing (also at prediction time): a code with training data at the node goes to its group's child. An ordinal category without data at that node goes to its lower neighbour's group (else its upper neighbour's), so ordinal groups stay intervals. Any other code without data at the node (a nominal category, the missing code, a category met only at prediction time) stops at that node, and the row gets that node's prediction.
- **New values at prediction time (23 Dec 2026):** a new number of an ordinal predictor goes with its lower neighbour (below the lowest training value: with the lowest), instead of stopping; the declared order of a pandas ordered categorical is not extended, so a category not declared in `fit` still stops the row, as does new text. Prediction warns about values without training data in predictors the model splits on. As built (Proposed: the name, the default and the wording): parameter `warn_unseen=True` of all four classes; False turns the warning off.
- Class probabilities of a node come from its case- and frequency-weighted class counts; the predicted class is the most probable (ties to the lower class). A continuous target's node prediction is its case- and frequency-weighted mean.
- Speed (one thread, 200,000 rows, 20 predictors of 10 categories): about 0.13 s for a nominal target, 0.8 s for a continuous one.

## 3. Public API
*(Last changed: 14 Dec 2026)*

Estimators follow the **scikit-learn interface**: fit / predict / predict_proba, get_params / set_params, and use in pipelines, GridSearchCV and clone().
- The interface is implemented directly rather than by inheriting `sklearn.base.BaseEstimator`, so scikit-learn is **optional**: integration works whenever it is installed. scikit-learn's estimator checks run in the test suite.

## 3a. Estimator classes
*(Last changed: 14 Dec 2026)*

**Single trees** (top level):
- **`fastchaid.CHAIDClassifier`**: nominal and ordinal targets, chosen with `target="nominal"` (default) or `target="ordinal"`. Ordinal is a classifier option because it predicts a class and is scored like one.
- **`fastchaid.CHAIDRegressor`**: continuous target (ANOVA F tests).

**Ensembles** (namespace `fastchaid.ensemble`, **same class names**):
```python
from fastchaid import CHAIDClassifier            # a single tree
from fastchaid.ensemble import CHAIDClassifier   # an ensemble of CHAID trees
```
- `fastchaid.ensemble.CHAIDClassifier` and `fastchaid.ensemble.CHAIDRegressor` take **all the single-tree parameters** (shared through a common base class) **plus the ensemble options as parameters of the class** (section 10.5).
- Options that do not apply to the chosen ensemble type are rejected with a clear error (never silently ignored).
- Because both kinds share a class name, the documentation recommends `import fastchaid.ensemble as fce` when a script uses both. The ensemble classes print as `ensemble.CHAIDClassifier(...)`, so logs and grid-search results show which one was used.
- Rejected:
  - separate class names (`CHAIDForest*` / `CHAIDBagging*` / `CHAIDBoosting*`);
  - an `ensemble=` argument on the single-tree classes, either as flat keyword arguments or as `Bagging(...)` / `Boosting(...)` settings objects.

**All estimators:**
- All take the tree algorithm as `method="chaid"` or `"exhaustive"` (CHAID or Exhaustive CHAID).
- Classifier / regressor split: scikit-learn tools (`cross_val_score`, `GridSearchCV`, ...) choose their default scoring, and how they split data for cross-validation, from whether an estimator is a classifier or a regressor.
- Rejected for the target types: three classes (a separate ordinal class adds no tool behaviour); one class with a `target_type` (tools couldn't tell classifier from regressor).

## 3b. Default parameter values (SPSS defaults)
*(Last changed: 14 Dec 2026)*

A plain `CHAIDClassifier()` / `CHAIDRegressor()` uses the **IBM SPSS Modeler default parameter values**:

| Setting | Default |
|---|---|
| Merge threshold (Kass step 2) | 0.05 |
| Re-splitting merged categories (Kass step 3) | **off** (when switched on: threshold 0.049, which must be stricter than the merge threshold) |
| Split threshold (Kass step 4, Bonferroni-adjusted) | 0.05 |
| Minimum node size to split | 100 |
| Minimum child size | 50 |
| Maximum depth | 5 |
| Maximum number of nodes | 1000 |

- Every value is a parameter. Kass's paper behaviour is obtained by switching step 3 on and removing the child, depth and node limits; the documentation shows this explicitly.
- The defaults only concern parameter values. The *algorithm* follows Kass by default where the sources differ, so trees can still differ from SPSS output unless the compatibility switch (section 3c) is set.
- Ensemble defaults: section 10.5.

## 3c. Kass / SPSS compatibility switch
*(Last changed: 14 Dec 2026)*

A parameter selects how the two algorithm differences between the sources are handled, e.g. `compat="kass"` (**default**) or `compat="spss"`. The parameter name is to be fixed with the API.

| Difference | `"kass"` (default) | `"spss"` |
|---|---|---|
| Missing values of ordinal predictors (floating category) | may join any group *during* merging (step 2) | attached only *after* merging (SPSS step 6) |
| Degrees of freedom of pairwise merge tests | 2 x d sub-table on d - 1 df, d = target categories in the node | only the target categories present in the two categories being compared |

- Purpose: results can be checked against SPSS Modeler when required.
- Cost: small extra code in the merge kernel. The test suite checks both settings, including Kass's worked example (Table 2) for `"kass"`.

## 3d. Parameters and fitted attributes as built (build step 8, 15 Dec 2026): Proposed
```python
CHAIDClassifier(target="nominal", *, method="chaid", compat="kass", alpha_merge=0.05,
                alpha_split=0.05, resplit=False, alpha_split_merge=0.049, min_parent=100,
                min_child=50, max_depth=5, max_nodes=1000, chi2="pearson", scores=None,
                epsilon=0.001, max_iterations=100, max_bins=10, predictor_types=None, n_jobs=-1,
                warn_unseen=True)
CHAIDRegressor(*, method=..., ... the same without target, chi2 and scores)
fit(X, y, sample_weight=None, case_weight=None)
```
- `sample_weight` = **frequency weights** (scikit-learn's name, so its tools pass weights through; a weight of 2 counts a row twice, which is exactly scikit-learn's own equivalence check); `case_weight` = SPSS case weights. Negative weights are an error; rows with a zero or missing weight are not used.
- `chi2` (`"pearson"` / `"likelihood"`), `scores` (ordinal target only), `epsilon` and `max_iterations` (expected frequencies). Named `max_iterations` rather than `max_iter` because scikit-learn treats `max_iter` as an optimiser's limit and then requires an `n_iter_` result.
- `predictor_types`: a list in column order or a dict by column name (section 4a); `max_bins`: bins of continuous predictors.
- Methods: `fit`, `predict`, `predict_proba` (classifier), `apply` (node ids), `score` (accuracy / R²), `get_params` / `set_params`, `set_output(transform="pandas")` (Series / DataFrame with the input's index), `to_text`, `to_rules`, `to_frame`, `get_depth`; properties `node_count`, `n_leaves`.
- Fitted attributes: `tree_`, `encoder_`, `classes_` / `n_classes_` (classifier), `n_features_in_`, `feature_names_in_` (DataFrame with string column names only), `n_samples_fit_`.
- A float target with non-integer values given to the classifier is an error that points to the regressor (scikit-learn's "Unknown label type" convention).
- scikit-learn's estimator checks (1.10) all pass for the classifier (nominal, ordinal, exhaustive / spss) and the regressor, run with small size limits (`min_parent=2, min_child=1`) because the SPSS defaults do not split the checks' tiny datasets.

## 4. Dependencies
*(Last changed: 15 Dec 2026)*

- **Runtime (required):** numpy only.
- **Optional, fully supported when installed:** pandas (section 4a), scikit-learn (ecosystem integration).
- **Build only:** meson-python (with Meson and Ninja), Cython, numpy headers, and a C compiler (section 9.6). Users on Windows x64 and Linux (x64, ARM) install prebuilt wheels and need no compiler; macOS users install from source, which needs Apple's command-line compiler tools (section 13.3).
- **Tests only:** pytest, scipy and mpmath (reference values; mpmath gives 50-digit values far in the tail), scikit-learn, pandas.
- **Docs only:** Zensical (pinned version) and mkdocstrings-python (section 9.5).

## 4a. pandas support
*(Last changed: 23 Dec 2026)*

pandas is **optional but first-class**: with pandas installed, the library works natively with pandas objects. Without it, NumPy input works through a separate (small) input path.
- **Input:** `fit` / `predict` accept DataFrames and Series, and column names become the feature names. pandas types are recognised:
  - categorical columns: ordered ones become ordinal predictors, unordered ones nominal;
  - pandas 3 string columns;
  - nullable types (`Int64`, `boolean`) and `pd.NA`, all treated as missing.
- **Column order (23 Dec 2026):** a model fitted on a DataFrame matches the columns of a new DataFrame **by name**, in any order. The labels of `DataFrame.columns` are saved as they are, whatever their type (text, numbers, dates, ...), and matched as they are. Missing, additional or duplicated column names are an error (duplicates also in `fit`). Arrays have no names and are read by position. Version 0.1.0 rejected reordered DataFrames, following scikit-learn's convention.
- **Target:** a Series target is accepted, including an ordered categorical for an ordinal target.
- **Output:** `predict` / `predict_proba` can return a Series or DataFrame that keeps the input index, following scikit-learn's `set_output(transform="pandas")` convention. The fitted tree can be exported as a DataFrame (one row per node).
- **Tests:** a dedicated pandas test suite covers all of the above.
- Reason: keeps the required dependencies minimal (numpy only) while giving pandas users full support.

**Encoding details (build step 5, 15 Dec 2026): Proposed** (implemented in `_encode.py`):
- Every predictor becomes uint16 codes: one per category, then `missing_code` (= number of categories) and `unseen_code` (= missing_code + 1). Up to 65,533 categories per predictor.
- Default predictor type (as SPSS measurement levels): numeric columns are continuous, ordered pandas categoricals ordinal, everything else (strings, booleans, unordered categoricals) nominal; date/time columns are refused. `predictor_types` (a list, or a dict by column name) overrides.
- Continuous predictors are binned once, before growing, with the SPSS rule (k = 10) using **frequency weights** (case weights do not count rows); they then behave as ordinal predictors whose missing code is the floating category.
- Categories met only at prediction time get `unseen_code` (except new numbers of an ordinal predictor, section 2); the row stops at the first node that splits on that predictor and takes that node's prediction (section 2, "Tree growing").
- Rows used in fitting (SPSS "Blank Handling"): target present, at least one predictor present, frequency and case weights present and positive.

## 5. Performance backend
*(Last changed: 15 Dec 2026)*

**Cython** compiled code for summary-table building, category merging (Kass steps 2-3, Exhaustive CHAID), all statistical tests, the **tree-growing loop itself** and prediction (organisation: section 9.3). The chi-square and F p-values come from the library's own C functions, computed in log space so they stay exact where scipy's `logsf` underflows to -inf. No scipy at runtime.
- Reason: a prototype measured 250-1000x faster than pure Python.
- **Accuracy of the p-values (build step 1, 15 Dec 2026):** log p-values agree with 50-digit mpmath values to about 1e-14 of max(1, |log p|) over chi-square df 1-5000 and F df (1-200, 1-400,000, also non-integer), including tails far beyond where scipy returns -inf. Two techniques make this hold for the F test with many rows: Temme's form of the prefactors (no subtraction of large, nearly equal numbers), and, when x is close to 1 and the result is small, a continued fraction in double-double arithmetic that keeps x = 1 - y exact. Cost: about 0.1 us per chi-square p-value, 0.3-0.6 us per F p-value, up to about 7 us in the F tail with many rows. The build forbids fused multiply-add contraction (`-ffp-contract=off`), so results do not depend on compiler or CPU.
- Why the growing loop is compiled too: in an ensemble, Python overhead per node (~50-100 us) multiplies by trees x nodes (e.g. 500 x 200 = 100,000 node steps, 5-10 s of pure overhead), so a whole tree must grow inside one compiled call. The baseline benchmark (section 12) confirmed this: with Python driving the tree, threads gave the prototype almost nothing.
- Rejected: Numba (heavy llvmlite dependency, JIT warm-up), Rust/PyO3 (second language and toolchain), pure Python (too slow).

## 6. Concurrency
*(Last changed: 14 Dec 2026)*

Python's standard library `concurrent.futures.ThreadPoolExecutor`. The compiled code releases the GIL, so the threads run in true parallel.
- Reasons: no dependency; no pickling, processes or `__main__` guard; one control parameter (`n_jobs`); scales unchanged on free-threaded Python (3.13t/3.14t); all trees of an ensemble share the same encoded data read-only, with no copies.
- Rejected:
  - OpenMP: patchy support on MSVC and macOS; competes with numpy's threads; multiplies threads when nested inside GridSearchCV(n_jobs=k).
  - joblib: a dependency, and its default backend uses processes.
  - multiprocessing: copying (each worker would hold its own copy of the dataset), slow start-up on Windows, duplicated memory.
  - raw C threads: two platform code paths for no gain.

## 6a. The `n_jobs` parameter
*(Last changed: 14 Dec 2026)*

`n_jobs` is the library's own constructor parameter. The name and meanings follow scikit-learn's convention; it is translated into `ThreadPoolExecutor(max_workers=...)`, with no joblib involved.
- **Default: `n_jobs=-1` (all available cores).**
- `None` or `1` = no threads (the sequential path); `-1` = all available cores (`os.process_cpu_count()` on 3.13+, else `os.cpu_count()`); `-2` = all but one, and so on; a positive number = that many threads.
- Difference from scikit-learn: there, `None` means "1 unless inside a joblib `parallel_backend` block". The library cannot see that context without joblib, so `None` always means 1.
- Consequence of the default: small fits still start no threads (section 8), but large fits use every core. When the estimator runs inside other parallel code (e.g. `GridSearchCV(n_jobs=k)`), the documentation must tell users to set `n_jobs=1` on the estimator to avoid oversubscription.

## 7. Known limits of the thread pool, and mitigations
*(Last changed: 14 Dec 2026)*


| # | Limit | Mitigation | When |
|---|---|---|---|
| 1 | Little parallelism at the root (one node, M tasks) | Split big nodes into row chunks; partial tables are summed | Initial design |
| 2 | Waiting at the end of each level for the slowest task | Grow without levels: split a node as soon as its predictors finish; renumber nodes in a fixed order at the end | Later |
| 3 | Uneven task costs | Dynamic scheduling, most expensive tasks first (cost estimate) | Later |
| 4 | Per-task overhead (5-20 us) dominates tiny tasks | Adaptive dispatch (section 8): small branches grown entirely in compiled code | Initial design |
| 5 | Table building limited by memory speed | Each node's rows stored contiguously, regrouped in place on split; codes stored as 1-2 byte integers | Initial design |
| 6 | Thread count changing floating-point sums, and so the tree | Fixed row-chunk boundaries independent of the thread count, combined in chunk order; per-tree random seeds in ensembles: bit-identical results for any n_jobs | Initial design |
| 7 | Nested parallelism (e.g. inside GridSearchCV) | Default n_jobs=-1 (section 6a); documentation tells users to set n_jobs=1 inside other parallel code | Documentation |
| 8 | Thread pools left alive between fits (fork safety) | One pool per fit, shut down afterwards | Configuration |
| 9 | Ctrl+C cannot interrupt GIL-free code | Long loops (tree growing, step 3 enumeration, row-effects iterations) check a cancel flag; shutdown cancels queued tasks | Initial design |
| 10 | Free-threaded Python | Cython modules declared `freethreading_compatible`; compiled code holds no shared mutable state | Initial design |

## 8. Adaptive dispatch (threaded vs sequential)
*(Last changed: 15 Dec 2026)*

A **per-branch switch** chooses between the thread pool and in-thread execution.
- **Decision rule:** an estimated-work model, not the row count alone: rows x predictors for table building, plus sum of categories² x classes for merging (more for Exhaustive CHAID and step 3). Compared against pool start-up (~0.2-1 ms) and per-task overhead (~5-20 us).
- **Whole fit:** below the threshold no pool is created at all, which covers most small datasets and cross-validation fits.
- **Per branch:** big nodes are dispatched to the pool (row-chunked if needed). A child never has more rows or categories than its parent, so once a node falls below the threshold its whole branch runs sequentially without further checks. Checks therefore happen only on big nodes and the first small node of each branch (under 1 ms per fit even in the worst case).
- **Sequential path:** the **whole remaining subtree** of a small branch is grown inside one call to the compiled tree grower (section 9.3), with no Python involved. (Previously listed as a deferred option; the ensemble requirement made it the standard path.)
- **Bagging ensembles:** with at least as many trees as cores, one task per tree, each tree grown entirely in compiled code with no threading inside trees. With fewer trees than cores, or a single tree on big data, the per-branch switch above applies inside trees.
- **Boosting:** rounds are sequential, so the per-branch switch applies inside each tree.
- **Same result on all paths:** all paths run the same compiled code with the same combination order (and the same per-tree seeds in ensembles), so the choice affects speed only, never the result. The test suite forces each path and asserts identical trees.
- `n_jobs=1` always takes the sequential path.
- **Thresholds:** measured by benchmark (section 9.4) on Windows and Linux and built in; macOS uses the Linux values until it can be measured; an advanced parameter overrides them.

**As built (build step 7, 15 Dec 2026): Proposed change to the per-branch switch above.** Growing a separate branch as a whole subtree on its own thread cannot respect `max_nodes` (default 1000) in breadth-first order, because whether a node may still split depends on the nodes made in *other* branches before it. So the parallel path works **level by level** instead (implemented in `_dispatch.py` with the stepwise `_entry.Grower`):
- the nodes of one level are evaluated in parallel: small nodes batched into tasks of about `batch` work, big nodes (at least `big_node` work) with one task per predictor, and also split into row chunks when there are fewer predictors than threads (section 7, limit 1; the chunk tables are added in chunk order, so the sums equal the sequential ones exactly);
- the level's splits are then decided in node order (so `max_nodes` gives exactly the breadth-first tree), and the rows of the split nodes are regrouped in parallel;
- once the rest of the tree is below the `fit` threshold, it is finished sequentially in one compiled call, as is a whole fit that starts below it.
- Every path runs the same compiled steps with the same order of additions; the tests force every path for `n_jobs` 1, 2, 3 and 8 and compare all arrays bit for bit.
- Ctrl+C: compiled loops check a cancel flag per node and per predictor; a long sequential fit runs in a helper thread so the main thread can set the flag. Measured: a fit that would run for minutes stops within a second.
- Measured on 2 cores, 1,000,000 rows x 20 predictors: nominal target 0.43 s with 1 thread, 0.25 s with 2; continuous target 2.7 s and 1.5 s. The thresholds are provisional until step 11 measures them.

## 9. File structure: in progress (decided with the project owner, question by question)

### 9.1 Repository layout (flat layout since 16 Dec 2026; "src" layout before)
*(Last changed: 16 Dec 2026)*

```
fastchaid/              repository root
  pyproject.toml        package metadata + build system (section 9.6)
  meson.build           top-level build description (section 9.6)
  zensical.toml         documentation site settings (section 9.5)
  fastchaid/            the package
  tests/                tests and benchmarks (section 9.4)
  docs/                 documentation sources (section 9.5)
```
- **Changed by the owner on 16 Dec 2026** from the "src" layout (`src/fastchaid/`) to this flat layout. The import name is `import fastchaid` in both layouts.
- Development workflow: install once in editable mode (`pip install -e . --no-build-isolation`, section 9.6). Edits to Python files take effect immediately, changed Cython files are recompiled automatically on the next `import fastchaid`, and imports work from any folder, including the repository root (meson-python's import hook comes before the folder on `sys.path`).
- **Known consequence:** with a normal (non-editable) install, Python started inside the repository root finds the uncompiled `fastchaid/` folder first and fails with an ImportError for `fastchaid._native`. Run such code from another folder. The release builds are not affected: cibuildwheel tests the wheels from a temporary folder holding only `tests/`, `docs/` and `pyproject.toml`.
- Before 16 Dec 2026 the "src" layout was used, chosen because tests then always run against the installed, compiled package.

### 9.2 Package modules (split by responsibility, with a public `ensemble` subpackage)
*(Last changed: 16 Dec 2026)*

```
fastchaid/
  __init__.py       public API: CHAIDClassifier, CHAIDRegressor (single trees),
                    __version__. Does not import the ensemble subpackage.
  ensemble/         public subpackage: from fastchaid.ensemble import ...
    __init__.py     exposes CHAIDClassifier, CHAIDRegressor (ensembles), nothing else
    _base.py        shared ensemble machinery: encode once, store many trees,
                    combine predictions, option validation per ensemble type
    _bagging.py     bootstrap weights, random predictor subsets, out-of-bag scoring
    _boosting.py    AdaBoost (continuous) and SAMME (categorical) rounds
    _measures.py    SPSS measures: accuracy (naive / reference / ensemble /
                    each tree), diversity
  _estimators.py    shared base class + single-tree estimators: scikit-learn
                    interface (parameters and their checks, get/set_params, fit,
                    predict, predict_proba, apply, score, tags, set_output)
  _encode.py        input -> compact codes: predictor-type detection, missing
                    values (incl. pd.NA), binning, fitted encoders reused by
                    predict; numpy and pandas paths; encoded once, shared by
                    all trees of an ensemble
  _dispatch.py      parallel policy (trees vs nodes, per-branch switch),
                    thread pool
  _tree.py          fitted tree as compact arrays (parent, children, split
                    predictor, category->child map, class counts or mean,
                    split statistics used by CSI); text / rules / DataFrame export
  _importance.py    predictor importance for single trees and ensembles
                    (section 11): CSI from the trees' split statistics
                    (numpy) + ensemble averaging; exact variance-based
                    importance (group means of predictions)
  _compat.py        the only place that detects optional pandas / scikit-learn
  _native/          compiled code (section 9.3)
  py.typed          marks the package as typed
  meson.build       lists the Python files to install (section 9.6)
```
(The `ensemble/` subpackage replaces the earlier single `_ensemble.py`; a plain `import fastchaid` does not load ensemble code.)

Data flow: `fit` -> estimator (parameter checks) -> `_encode` -> `_dispatch` -> `_native` -> `_tree`. `predict` -> estimator -> `_encode` (same encoders) -> `_native` prediction -> output. Importance: estimator -> `_importance` -> `_tree` (CSI), or -> `_dispatch` -> `_native` prediction (exact variance-based importance).

**Import rules** (one direction only; checked automatically by a test):
1. `fastchaid/__init__` imports only `_estimators`; `ensemble/__init__` imports only its own modules.
2. `_estimators` and the `ensemble` modules may import `_encode`, `_dispatch`, `_tree`, `_importance`, `_compat`; the `ensemble` modules may also import the shared base class from `_estimators`.
3. `_dispatch` may import `_native` and `_tree`.
4. `_encode` and `_tree` may import `_compat`.
5. `_importance` may import `_tree`, `_dispatch` and `_compat`. It never imports `_native` directly: the variance-based importance's predictions go through `_dispatch`, so rule 3 (only `_dispatch` touches compiled code) stays intact.
6. `_native` imports no Python modules from the package.
7. Only `_compat` imports pandas or scikit-learn.
8. Nothing outside `ensemble/` imports from it.

Reason: each module has one job, and the one-way imports prevent the tangle of the earlier attempt (a wrapper reaching into another file's internals).

### 9.2a Importance module (`_importance.py`, shared)
*(Last changed: 14 Dec 2026)*

- **One shared module** for single trees and ensembles, so CSI and the variance-based importance each exist in exactly one place.
- **CSI:** sums and normalises the per-split statistics already stored in `_tree`'s arrays (numpy; cheap, done at the end of `fit`); ensembles average the per-tree results there too.
- **Exact variance-based importance (section 11.2), computed at the end of every `fit`:** finding each predictor's groups and combining the group means is Python (numpy). The costly part, rows x groups predictions per predictor, runs in compiled code (`_native/_predict.pyx`), reached through `_dispatch`. The (predictor, group) batches are independent, so `_dispatch` runs them on the thread pool (same `n_jobs`, same adaptive switch as section 8).
- Rejected: CSI as a method in `_tree.py` with the other measure in a separate module (CSI logic split between the tree and the ensemble base); the whole computation compiled in a separate `_native` module (the Python part is bookkeeping, prediction is already compiled, and it adds compiled code to test).

### 9.3 Compiled code (several Cython modules, ensemble-ready)
*(Last changed: 16 Dec 2026)*

```
fastchaid/_native/
  __init__.py
  _distributions.h    plain C: log-space chi-square and F p-values,
                      log-binomials, Stirling numbers
  _random.pxd/.pyx    small fast random-number generator, one stream per tree
  _stats.pxd/.pyx     statistical tests (Pearson, likelihood ratio, case
                      weights, row effects, F) + Bonferroni
  _tables.pxd/.pyx    table building (fixed row chunks) + in-place row regrouping
  _merge.pxd/.pyx     merging engine: Kass steps 2-3, Exhaustive CHAID,
                      floating categories, minimum child size, Kass/SPSS switch
  _grow.pxd/.pyx      compiled tree grower: node queue, best-predictor choice
                      (Kass step 4), stopping rules, random predictor subsets
  _predict.pyx        routes rows through one or many trees
  _entry.pyx/.pyi     the ONLY Python-facing module: packed settings object,
                      grow_tree (whole tree or subtree), node-level tasks for
                      big single trees, predict
  meson.build         one entry per Cython module (section 9.6)
```
- Reasons:
  - Each part is tested on its own against an independent reference (statistics vs scipy, merging vs Kass's Table 2 and hand-worked cases, tables vs numpy).
  - It stays in Cython throughout, with bounds-checked debug builds and typed arrays.
  - scikit-learn's tree code uses the same pattern (several .pyx files connected through .pxd files, calling each other at C speed).
  - One door from Python (`_entry`) keeps the internals private.
  - Exception (15 Dec 2026, build plan): each compiled module may also expose a few small Python-callable test functions (names starting with `_test_`), used only by the test suite, so statistics, tables and merging can be tested on their own; library code still goes through `_entry` only.
  - The math lives in a plain C header, the easiest piece to check against the formulas.
- Python/C boundary:
  - Data passes once per fit without copying (codes as 1-2 byte integers column by column, row indexes, target, weights).
  - Settings are packed once into a read-only object, because converting ~15 Python arguments on every call costs ~1 us each.
  - Results come back as flat arrays rather than Python lists.
  - Working memory is per call, and there is no changing global state.
- Rejected: one ~1,500-line .pyx (concerns blur together); a C core with thin Cython bindings (writing the algorithm in C, losing Cython's debug mode; reuse from other languages is not a goal).
- Cost: about ten extra build-configuration lines; .pxd files must match the .pyx files (a mismatch fails at compile time).

### 9.4 Tests and benchmarks (flat folder; benchmarks inside tests/)
*(Last changed: 12 Dec 2026)*

```
tests/
  conftest.py              shared fixtures (incl. forcing threaded / sequential
                           paths); registers the benchmark marker and flag
  data/                    small reference datasets (Kass Table 2, SPSS outputs)
  test_distributions.py    p-value functions vs scipy, incl. far tail
  test_stats.py
  test_merge.py
  test_classifier.py
  test_regressor.py
  test_ensemble.py
  test_importance.py       CSI and exact variance-based importance
  test_pandas.py
  test_sklearn_compat.py   scikit-learn estimator checks
  test_kass1980.py         Kass's worked example (Table 2)
  test_imports.py          the import rules of section 9.2
  test_bench_fit.py        benchmarks (marked; skipped by default)
  test_bench_ensemble.py
  test_bench_predict.py
  test_bench_importance.py
  test_bench_dispatch.py   measures the dispatch thresholds of section 8
  test_bench_baseline.py   the comparison of section 12 (fastchaid vs scikit-learn)
  ...                      further test_*.py files directly in tests/
```
- Test runner: **pytest** (test-only dependency, never needed by users).
- All test files sit directly in `tests/`; one test file per topic.
- **Benchmarks** live in the same folder as `test_bench_*.py` files, marked `@pytest.mark.benchmark` and **skipped by default**, so a normal `pytest` run checks correctness only. They run with `pytest --benchmark`.
- Rejected: grouping by kind of test (unit / integration / reference / benchmarks) and mirroring the package folders; a separate `benchmarks/` folder at the root, either as plain scripts or with airspeed velocity (asv).
- **What the benchmarks are for:** (1) showing fastchaid's speed against scikit-learn (section 12, feeding `docs/performance.md`); (2) measuring the dispatch thresholds of section 8 per platform; (3) catching slowdowns before a release. They take minutes on large data, which is why a normal `pytest` run skips them.
- **Details (12 Dec 2026):**
  - The `--benchmark` flag and the marker are defined in `conftest.py`, and timing uses the standard library (`time.perf_counter`, best of several runs), so there is no plugin dependency (about 10 lines). Rejected for now: the `pytest-benchmark` plugin (statistics, run history and run-to-run comparison, at the cost of one more test-only dependency); it can be added later if comparing runs by eye becomes tedious, and the flag would then be renamed to avoid clashing with its `--benchmark-*` options.
  - `test_bench_dispatch.py` reports the measured thresholds for the platform it runs on; the built-in values in `_dispatch.py` are updated from those reports by hand for Windows and Linux (macOS uses the Linux values until measured).
  - Benchmarks also assert that the threaded and sequential paths give identical results on the data they time, so a speed run doubles as a large-data correctness check.

### 9.5 Documentation (Zensical; NumPy docstrings; design record split)
*(Last changed: 16 Dec 2026)*

**Tool: Zensical** (settings in `zensical.toml` at the repository root), with API pages generated from docstrings by **mkdocstrings** (Python handler, `docstring_style: numpy`). All pages are plain Markdown.
- Reasons (checked 11 Dec 2026):
  - Material for MkDocs is in maintenance mode (critical fixes and security updates only; end of life announced for 2027), so starting on it would likely mean migrating around the first release. Its team now develops Zensical, which reads MkDocs-style configurations.
  - Zensical's mkdocstrings support is still marked preliminary, but the library needs only the basics (four public classes, NumPy docstrings, cross-page links), and cross-references and an `objects.inv` inventory (for linking from other documentation sites) were added during 2026.
  - Faster builds for previewing while writing.
- **Safeguards:**
  1. The Zensical version is **pinned** in the docs-only dependencies, so an update cannot silently break the site; upgrades are deliberate.
  2. The docs are **built with warnings treated as errors** as a step of the release checklist (section 13.4; the release workflow does not build the docs), so a broken API page or link stops the release.
- **Fallback:** the same `docs/` pages build with MkDocs + Material (`mkdocs.yml`) if a Zensical gap blocks something; only the configuration file changes, not the Markdown or the docstrings.
- Rejected: MkDocs + Material as the primary tool (maintenance mode, end of life announced); Sphinx (reST-first tooling, heavier configuration; the de facto standard in numpy / scikit-learn, but not preferred here); Markdown files without a site (no generated API reference or search; hand-written API pages drift from the code).

**Docstrings: NumPy style** (`Parameters` / `Returns` / `Attributes` / `See Also` / `References` / `Examples` sections), the standard of numpy, pandas and scikit-learn. `help()` in the console shows the same text.
- Where the API reference comes from: mkdocstrings reads the Python source statically, so it documents the public Python classes (`_estimators.py`, `ensemble/`), which hold all user-facing docstrings. The compiled modules are internal; `_native/_entry.pyi` stubs keep their signatures visible to type checkers and editors.
- Docstrings carry runnable `Examples`; the test suite runs them (pytest doctest mode), so examples cannot go stale.

**Folder (proposed):**
```
docs/
  index.md               what fastchaid is, installation, a 10-line example
  user_guide/            6 pages
    quickstart.md        install, first tree, predict; numpy and pandas
                         input and output (section 4a)
    algorithms.md        Kass 1980 steps, Exhaustive CHAID, target types,
                         Bonferroni, binning, weights; how CSI is computed
                         from the split tests (section 11.1)
    kass_vs_spss.md      the compatibility switch (section 3c) and the
                         SPSS default values (section 3b)
    ensembles.md         bagging, random predictor subsets (per tree:
                         random subspace; per split), boosting,
                         combining rules, out-of-bag
    feature_importance.md  using and reading feature_importances_ for trees
                         and ensembles, comparison with scikit-learn's
                         impurity importance (11.1, 11.3); exact variance-based
                         importance (11.2)
    parallelism.md       n_jobs, nesting inside GridSearchCV (sections 6-8)
  api/
    single_trees.md      ::: fastchaid.CHAIDClassifier / CHAIDRegressor
    ensemble.md          ::: fastchaid.ensemble.CHAIDClassifier / CHAIDRegressor
  examples/              worked examples as Markdown pages (format below)
  developer/
    design.md            architecture, threading, file structure,
                         rejected options (from this record)
    contributing.md      building from source, running tests and benchmarks
  performance.md         speed and fit quality vs scikit-learn
  changelog.md           what changed in each release
  references.md          Kass 1980, Biggs et al. 1991, SPSS guide, Saltelli
```
- **Examples (Markdown, run in tests).** Plain `.md` pages with `>>>` code blocks; pytest runs them as doctests (`--doctest-glob="*.md"`), so an example that stops working fails the test suite. No extra tools. Rejected: Jupyter notebooks (need a notebook plugin whose Zensical support is uncertain; hard to review in git); Python scripts included into pages (outputs not shown unless captured).
- **`performance.md`.** Speed and fit quality against scikit-learn, from the baseline benchmark (section 12) re-run on fastchaid; regenerated from `tests/test_bench_baseline.py` for each release, with the machine and versions stated.
- **`changelog.md`.** One section per release.
- Not added: an FAQ page.
- **User guide (6 pages, 11 Dec 2026)**, a mix of the 7-page and 3-page options: the pandas page is folded into the quickstart (assumption: the owner's list had no pandas page); CSI's definition sits in `algorithms.md`, while `feature_importance.md` covers using and interpreting it.
- The rest of the layout (home page, two API pages, examples, developer section, references): as shown above (12 Dec 2026).

**This design record is split:** the user-facing parts (algorithms, the Kass / SPSS switch and defaults, ensembles, CSI and the variance-based importance) become `user_guide/` pages; the internal decisions (architecture, threading, file structure, rejected options) become `developer/design.md`. This project document remains the working record until then.

**As built (build step 12, 15 Dec 2026):** Zensical 0.1.6 with mkdocstrings-python 2.0.11, pinned in the `docs` dependency group; `zensical build --strict` passes. Two details (Proposed):
- The estimators' docstrings are written out in full in each class (the four classes repeat the common parameter text), because mkdocstrings reads the source statically and cannot follow docstrings assembled at import time. `tests/test_docs.py` checks that every parameter of every estimator is documented.
- The examples in `docs/*.md` and in the docstrings run through `tests/test_docs.py` (the standard library's doctest), so a plain `pytest` runs them without a `--doctest-glob` setting.

### 9.6 Build system (meson-python)
*(Last changed: 16 Dec 2026)*

**Build backend: meson-python**, the backend numpy, scipy and scikit-learn build with. Meson compiles the Cython modules; `pyproject.toml` names meson-python as the build backend.

Build files (one `meson.build` per folder that holds files to build or install):
```
CHAID/
  pyproject.toml                      [build-system]: meson-python, Cython, numpy;
                                      [project]: name, version, Python >= 3.12,
                                      dependencies = ["numpy"], optional extras
  meson.build                         project, compilers, Python + numpy + Cython
                                      setup; subdir('fastchaid')
  fastchaid/meson.build               installs the Python files; subdir('_native')
  fastchaid/_native/meson.build   one extension_module() per .pyx
```
- **Development:** `pip install -e . --no-build-isolation` once (Meson, Ninja, Cython and numpy installed in the development environment). Afterwards, changed `.pyx`, `.pxd` and `.h` files are **recompiled automatically on the next `import fastchaid`** (only what changed). (section 9.1).
- **Reasons:**
  - Same toolchain as numpy / scipy / scikit-learn, so their build files are a working reference for Cython + numpy + all three platforms.
  - Automatic, incremental rebuilds in editable installs.
  - Native support for Cython, MSVC on Windows, free-threaded builds, and debug builds with Cython's bounds checks (a build option, section 9.3).
- **Rejected:** setuptools with a `setup.py` (familiar, but editable installs need a manual rebuild after every `.pyx` change, and the build description is Python code); scikit-build-core (builds through CMake, a second build language for a pure Cython project).

---

## 10. Ensembles (bagging + boosting, in the first version)
*(Last changed: 14 Dec 2026)*

Ensembles of CHAID trees are in the **first version**, following the "Ensembles Algorithms" chapter of the IBM SPSS Modeler Algorithms Guide, plus random predictor subsets. Exposed as `fastchaid.ensemble.CHAIDClassifier` / `CHAIDRegressor` (section 3a).

### 10.1 Bagging (SPSS: "enhance model stability"), extended with random predictor subsets
- **SPSS bagging:** M bootstrap replicates of the training data (sampled with replacement, same size as the original), each represented as **simulated frequency weights**; one CHAID tree per replicate; every tree sees all predictors.
- **Extension:** an optional **random predictor subset** (`max_features`), drawn either once per tree (random subspace, Ho 1998; the default scope) or at every node (as in Breiman 2001; `feature_scope="node"`). With no subset, it is exactly SPSS bagging.
- **Out-of-bag rows:** rows with frequency weight 0 in a tree's replicate, available for out-of-bag scoring (`out_of_bag`).
- **Parallelism:** trees are independent; one task per tree when there are enough trees (section 8).

### 10.2 Boosting (SPSS: "enhance model accuracy")
- **Continuous target: AdaBoost** (Freund & Schapire 1996; Drucker 1997). Each round reweights the records by the previous model's errors and assigns a model weight; the ensemble predicts the **weighted median**.
- **Categorical target: SAMME** (multi-class AdaBoost). Records are reweighted after each round; the ensemble predicts by **weighted majority vote** (ties broken at random, using the seeded generator), with SAMME's ensemble probability formula.
- Reweighting is done through **analysis (case) weights**, using the library's case-weight support. Base models whose error is outside the allowed range are dropped from the ensemble, as in the guide.
- **Parallelism:** rounds are inherently sequential (each tree depends on the previous one's errors), so parallelism comes only from inside each tree (the per-branch switch, section 8).

### 10.3 Combining predictions and measures (SPSS)
- **Bagging, categorical target:** voting, highest probability, or highest mean probability (`combining_rule`).
- **Bagging, continuous target:** mean or median (`combining_rule`).
- **Boosting:** weighted majority vote (SAMME) / weighted median (AdaBoost); not configurable.
- **Measures:** accuracy of the naive model, the reference (single) model, the ensemble and each base model; **diversity** (0-1) of the base models' predictions.

### 10.4 Shared implementation points
- **Shared data:** input is encoded once; all trees read the same arrays, with no copies.
- **Randomness in compiled code:** a separate random stream per tree (or per boosting round) derived from the seed (`random_state` / `seed`, option 7), so results are identical for any `n_jobs`.
- **Prediction:** routing rows through all trees is compiled code (`_native/_predict.pyx`).
- Not included: SPSS's "very large datasets" mode (pass / stream / merge), a block-based scaling strategy that in SPSS requires Modeler Server.

### 10.5 Ensemble options (decided one by one)
*(Last changed: 16 Dec 2026)*

Parameters of `fastchaid.ensemble.CHAIDClassifier` / `CHAIDRegressor`, in addition to all single-tree parameters.

| # | Parameter | Values | Default | Applies to |
|---|---|---|---|---|
| 1 | `ensemble` / `ensemble_method` / `goal` (mutually exclusive) | `"bagging"` / `"boosting"`; `goal`: `"stability"` / `"accuracy"` | none set -> bagging | both |
| 2 | `n_estimators` | integer >= 1, or `None` (automatic) | `None`: 10, or 100 with random subsets | both |
| 3 | `max_features` | `None`, integer, fraction, `"sqrt"`, `"log2"` | `None` (SPSS bagging) | bagging |
| 4 | `feature_scope` | `"tree"` (random subspace), `"node"` (new subset at every split) | `"tree"` | bagging, when `max_features` is set |
| 5 | `combining_rule` | classifier: `"voting"`, `"highest_probability"`, `"highest_mean_probability"`; regressor: `"mean"`, `"median"` | `"voting"` / `"mean"` | bagging |
| 6 | `out_of_bag` | `False`, `True`, or a scoring function | `False` | bagging |
| 7 | `random_state` (alias `seed`) | integer, `None` (fresh randomness), numpy random generator | `666` | both |

**1. Ensemble type**
- Three interchangeable names, **mutually exclusive** (at most one may be set):
  - `ensemble="bagging" | "boosting"`: the main name;
  - `ensemble_method="bagging" | "boosting"`: alias;
  - `goal="stability" | "accuracy"`: SPSS's wording (stability = bagging, accuracy = boosting).
- **Default: none set -> bagging.** Reasons: its trees are independent, so it benefits most from the thread pool; with random subsets it becomes a random subspace ensemble (one subset per tree) or draws a new subset at every split; it is robust without tuning (boosting is sequential and more sensitive to noisy targets).
- Each is stored as its own constructor parameter (default `None`), so `get_params`, `clone` and grid search keep working. `fit` checks that at most one is set (scikit-learn's rules forbid validation in constructors) and raises a clear error otherwise. The resolved choice is recorded on the fitted model (e.g. `ensemble_`).
- `method` stays the tree algorithm (`"chaid"` / `"exhaustive"`) in all estimators, so it cannot be an alias here; `ensemble_method` takes that role.
- For reference: SPSS's CHAID node scripting property for this is `objective = "Standard" | "Boosting" | "Bagging" | "psm"`.

**2. Number of trees**
- **Name: `n_estimators`** (scikit-learn's name; expected by GridSearchCV users).
- **Default: automatic** (`n_estimators=None`): resolved at fit time to **10** for SPSS bagging and for boosting, and **100** when random predictor subsets are on (either scope). The value used is recorded after fitting (e.g. `n_estimators_`).
- Values: integer >= 1. Applies to both ensemble types (bootstrap samples for bagging, rounds for boosting).
- Sources: SPSS's default of 10 component models is confirmed in IBM's documentation (`COMPONENT_MODELS_N = 10**`, ENSEMBLES subcommand; CHAID node property `trails`, "Number of component models for boosting or bagging"). scikit-learn uses 100 for random forests.
- Reason for the automatic default: 10 matches SPSS, but is too few once random subsets make each tree weaker and noisier.

**3. Random predictor subsets**
- **Name: `max_features`** (scikit-learn's name, same values as its random forest).
- **Values:** `None` = all predictors (SPSS bagging); integer = exactly that many; fraction (e.g. `0.3`) = that share; `"sqrt"` = sqrt(number of predictors); `"log2"` = log2(number of predictors).
- **Default: `None` (SPSS bagging).** Random subsets are opt-in. Note: with the default scope (option 4), `max_features="sqrt"` alone gives a random subspace ensemble; a new subset at every split needs `max_features="sqrt", feature_scope="node"`.
- **Bagging only**, as in SPSS; with boosting the option is rejected.
- The Bonferroni adjustment counts only the predictors actually considered at a split, so the significance tests stay correct.

**4. Scope of the random subset**
- **Name: `feature_scope`**, values `"tree"` | `"node"`.
- `"tree"` (random subspace, Ho 1998): each tree draws its predictor set once and uses it throughout; every tree is an ordinary, readable CHAID tree on fewer predictors; less variety between trees.
- `"node"` (as in Breiman 2001): a fresh random set at every split; most variety, usually most accurate; individual trees are harder to read.
- **Default: `"tree"`** (keeps each tree individually interpretable).
- Only meaningful when `max_features` is set (otherwise rejected if changed from the default); bagging only.

**5. Combining rule**
- **Name: `combining_rule`** (SPSS's term).
- **Classifier:** `"voting"` (each tree votes; `predict_proba` = vote shares), `"highest_probability"` (the single most confident tree decides), `"highest_mean_probability"` (average the trees' class probabilities; soft voting, as in scikit-learn's random forests). **Default: `"voting"`** (SPSS Modeler's default for categorical targets; verified 15 Dec 2026, section 12.6).
- **Regressor:** `"mean"` or `"median"`. **Default: `"mean"`** (SPSS default, confirmed: `COMBINING_RULE_CONTINUOUS = MEAN**`).
- **Bagging only**; boosting always uses its weighted vote / weighted median, so the option is rejected there.
- For reference: SPSS's CHAID node properties are `set_ensemble_method = "Voting" | "HighestProbability" | "HighestMeanProbability"` and `range_ensemble_method = "Mean" | "Median"`.

**6. Out-of-bag scoring**
- **Name: `out_of_bag`**; values `False`, `True`, or a scoring function.
- **Default: `False`** (opt-in; no extra pass unless asked).
- Each row is predicted only by the trees whose bootstrap sample left it out (frequency weight 0; about 37% of rows per tree), combined with the chosen `combining_rule`. Gives an honest accuracy estimate without a separate test set.
- Reports: the score (accuracy for the classifier, R² for the regressor, or the given scoring function), plus per-row out-of-bag probabilities (classifier) or predictions (regressor). Fitted attribute names to be fixed with the API.
- Cost: one extra compiled prediction pass, plus tracking which rows each tree left out (stored, or recomputed from the tree's seed).
- **Bagging only**; boosting has no out-of-bag rows, so the option is rejected there.

**7. Random seed**
- **Name: `random_state`** (scikit-learn's name), with **`seed` as an alias**.
- **Default: `random_state=666`** (shown in the signature), so every fit is reproducible out of the box. `seed` defaults to `None`.
- **Values:** an integer (reproducible); `None` (scikit-learn's meaning: fresh randomness on every fit, for deliberately non-reproducible runs); a numpy random generator (for users managing their own random streams).
- **Alias rules:** if `seed` is set, it is used, and `random_state` must be left at its default; changing both raises a clear error at `fit`. An explicit `random_state=666` cannot be told apart from the default, so in that one case `seed` wins (documented).
- **What it controls:** bootstrap samples, random predictor subsets, and SAMME's random tie-breaking. Each tree (or boosting round) gets its own random stream derived from this seed, so the same seed gives the identical ensemble on any machine and for any `n_jobs`.
- **Ensemble classes only:** single CHAID trees are fully deterministic (ties broken by lowest index) and take no seed.

### 10.6 As built (build step 9, 15 Dec 2026): Proposed where the guide is silent or the agreed design left a detail open
Formulas from the owner's copy of the SPSS Modeler Algorithms Guide, "Ensembles Algorithms" (pages 130-134).
- **Modules:** `ensemble/_base.py` (options, seed, prediction in row blocks, the two classes), `_bagging.py`, `_boosting.py`, `_measures.py`, plus `_combine.py` (the combining rules, shared by prediction, measures and out-of-bag scoring). The ensemble classes do not subclass the single-tree classes, so `isinstance(model, fastchaid.CHAIDClassifier)` means "a single tree".
- **Bootstrap:** round(N) rows drawn with replacement, row k with probability f_k / N (the guide's sequential binomial draws give the same multinomial distribution); unusable rows are never drawn.
- **Random streams:** tree m's bootstrap, predictor subset and per-node subsets each come from their own stream of the seed (node subsets: one stream per node number), so the ensemble is the same for any `n_jobs` and either growing path.
- **`combining_rule` default** is stored as `None` and resolved to `"voting"` / `"mean"` for bagging; that way setting it with boosting can be rejected. The resolved rule is `combining_rule_` (`"samme"` / `"weighted_median"` for boosting).
- **Voting ties** go to the class with the highest mean probability among its voters (the guide's formula), then the lower class. **`predict_proba`** returns vote shares (voting and SAMME, weighted by model weight for SAMME), the most confident tree's probabilities (highest probability) or the mean probabilities. The guide's probability of the predicted class is available as **`predict_confidence(X)`**. SAMME ties are broken at random from the seed (reproducible for the same input).
- **Boosting:** AdaBoost and SAMME exactly as printed, records reweighted through case weights (checked against a by-hand implementation with single trees). Where the guide is silent: a perfect fit (zero error) ends boosting and is kept only if no earlier model was kept; models outside the guide's error range are left out but the weights are still updated ("analysis weights are always updated"); if no model is left, the first is kept with weight 1. `estimator_errors_` records every round's error.
- **Measures** (`measures_`): accuracy / R² on the training data, weighted by frequency weights, of the naive model, the reference model (one tree on the original data, grown for this purpose), the ensemble and each base model; bagging also gets diversity. The continuous-target diversity is implemented exactly as printed; it is negative when the trees' errors are positively correlated, which contradicts the guide's "between 0 and 1" (unverified).
- **Out-of-bag:** `oob_score_`, `oob_decision_function_` (classifier) / `oob_prediction_` (regressor), NaN for rows that no tree left out; in-bag rows are kept as packed bits during `fit` only.
- **scikit-learn checks** pass for bagging and boosting. The one exception is the bagging classifier's weights-versus-repeated-rows check: weighted bootstrap samples differ from samples of repeated rows (scikit-learn's own random forests have the same exception).

## 11. Predictor importance
*(Last changed: 12 Dec 2026)*

For **single trees and ensembles** alike, in `_importance.py` (section 9.2a):
- **First version: chi-square importance (CSI)**, `feature_importances_` (alias `feature_importance`), free at `fit` (11.1).
- **First version: exact variance-based importance**, a fitted attribute computed from the training data (11.2; agreed 12 Dec 2026). It replaces SPSS's Monte Carlo sensitivity, which was deferred on 11 Dec and dropped on 12 Dec 2026.

### 11.1 Chi-square importance (CSI): the `feature_importances_` attribute
*(Last changed: 12 Dec 2026)*

**Names (12 Dec 2026):** `feature_importances_` (scikit-learn's name, so tools that read it keep working) with the alias **`feature_importance`**. The alias is a read-only property returning the same array (see 11.4).

**Name: chi-square importance (CSI).** It is *not* called "MDI" (mean decrease in impurity, scikit-learn's measure): CHAID does not split on impurity, and CSI is built from CHAID's own split tests.

**Definition (single tree).** For each split *s* on predictor *j*:
- **Categorical target (nominal or ordinal):** contribution = max(0, X²ₛ − dfₛ) / N.
  - X²ₛ = the split's test statistic as used by the tree: Pearson X² or likelihood-ratio G² (the `chi2` setting); for an ordinal target, the row-effects statistic H².
  - dfₛ = its degrees of freedom. Subtracting df removes what the split would score by chance alone (under "no effect", a chi-square's expected value equals its df).
  - N = the tree's total (frequency-weighted) training count at the root.
- **Continuous target:** contribution = max(0, SS_between,ₛ − df₁ₛ × MS_within,ₛ) / SS_total,root: the F-test's between-groups sum of squares, minus its chance expectation (df₁ × the within-groups mean square), relative to the root's total sum of squares. The quantities are the F-test's; the F *ratio* itself is not summed (it is not additive). The name CSI is kept for all target types.
- CSIⱼ = sum of predictor *j*'s contributions, normalised so all predictors sum to 1; all zeros if the tree has no splits.

**Ensembles.**
- Bagging: the average of each tree's normalised CSI, over trees with at least one split, renormalised to sum to 1 (all zeros if no tree splits).
- Boosting: the same, weighted by each tree's model weight.

**Why it fits CHAID.**
- A split's chi-square grows in proportion to rows x effect, so X²/N measures "effect x share of rows". (For the likelihood-ratio statistic, G² equals 2 x node rows x the split's entropy decrease in nats, so G²/2N is exactly the entropy decrease weighted by node share; for a continuous target the F-test's between-groups sum of squares is exactly the variance decrease. These identities are background for the documentation, not a renaming.)
- CHAID only makes splits that pass a Bonferroni-adjusted significance test, bins continuous predictors into 10 categories, and merges categories, so CSI picks up far less noise than impurity importance on fully grown trees.

**Evidence (synthetic test, 10 Dec 2026).** 10,000 rows (5,000 for training): a binary predictor and a continuous predictor with real effects (true split about 0.47 / 0.53), a copy of the continuous predictor correlated 0.9 with no effect of its own, and two pure-noise predictors (one with many values, one binary).

| Predictor | CSI, single CHAID tree | CSI, 50 bagged trees | SPSS sensitivity (Monte Carlo, as in the guide), single tree | scikit-learn random forest MDI |
|---|---|---|---|---|
| strong (binary) | 0.481 | 0.444 | 0.439 | 0.090 |
| medium (continuous) | 0.516 | 0.502 | 0.546 | 0.341 |
| correlated copy | 0.000 | 0.016 | 0.005 | 0.295 |
| noise, many values | 0.000 | 0.027 | 0.005 | 0.259 |
| noise, 2 values | 0.003 | 0.011 | 0.006 | 0.016 |

CSI agreed with variance-based (SPSS-style) importance and with the true effects; scikit-learn's impurity importance on a fully grown forest ranked pure noise and the effect-less copy above the strongest real predictor. One synthetic dataset with independent real effects; correlated predictors and small samples are to be tested before release.

**Rejected:**
- **"LogWorth"** (node share x −log₁₀ adjusted p): a p-value already grows more extreme with node size, so weighting by node share counts size twice and the root split dominates (0.15 / 0.85 on the test above, against a truth of about 0.47 / 0.53).
- **Raw X² without the df correction:** chance-level splits (small nodes, many groups) would contribute.

### 11.2 Exact variance-based importance (replaces SPSS sensitivity)
*(Last changed: 13 Dec 2026)*

**Decision (12 Dec 2026):** the library computes variance-based importance **exactly**. SPSS's sensitivity method (the Monte Carlo procedure of the SPSS guide) and Monte Carlo sampling in general are **not used anywhere** in the library. Seeding remains only where randomness is part of the method itself: ensembles (`random_state` / `seed`, section 10.5 option 7).

**What it measures.** Sⱼ = V(E(f | Xⱼ)) / V(f): the share of the model's prediction variance explained by predictor j alone, with Xⱼ taken as independent of the other predictors (first-order sensitivity; Saltelli 2002). This is the same quantity the SPSS guide estimates by sampling, so it is comparable with SPSS's "Predictor Importance" chart up to SPSS's sampling noise. It is computed from the training data during `fit` (see API below).

**Why exact is possible.** SPSS samples because its method must work for any model. A tree uses Xⱼ only through a handful of groups: the intervals between its split points on Xⱼ, or its merged categories (for an ensemble, the groups of all its trees combined; encoding is shared, so at most the bins / categories of each predictor).

**Computation.**
- For each group g of Xⱼ: E(f | Xⱼ in g) = the mean prediction over all rows of the data, with column j set to g.
- Sⱼ = the variance of these means across groups (each group weighted by its share of rows), divided by the variance of f over the rows.
- Categorical target: f = each category's predicted probability (a 0/1 indicator of the predicted class can have zero variance, e.g. when every row is predicted "no default"); Sⱼ per category, averaged.
- Ensembles: f = the ensemble's combined prediction (one run, not one per tree).
- Normalised to sum to 1. Never negative; no sampling, seed, convergence loop or clipping; the same data always gives the same result, for any row order and any `n_jobs`.
- Weights (Proposed): means and shares weighted by frequency weights, as if the data were expanded; case weights not used.
- Cost: rows x groups predictions per predictor, in the compiled prediction code (`_native/_predict.pyx`) through `_dispatch`; the (predictor, group) batches are independent, so they run on the thread pool.

**Check (12 Dec 2026)**, scikit-learn depth-5 tree on the section 11.1 test data (strong / medium / correlated copy / noise many values / noise 2 values): exact 0.418 / 0.569 / 0.012 / 0.001 / 0.000, in 0.02 s. The SPSS guide's Monte Carlo with three seeds gave 0.414-0.422 / 0.548-0.560 / 0.015-0.020 / 0.005-0.009 / 0.005-0.006: scattered around the exact values, with small spurious values for the noise predictors.

**Caveat (same as SPSS's).** Accurate for independent predictors and models without interactions; otherwise the ranking is still meaningful but values may be off.

**Ships in the first version (12 Dec 2026).**

**API rule (12 Dec 2026): importances exist only on a fitted model.** Like `feature_importances_`, the variance-based importance is a **fitted attribute**, computed during `fit` from the training data (encoded once, already in memory), not a method called with new data. **Name (12 Dec 2026): `predictor_importance`** (SPSS's term for this measure). Implemented as a read-only property (see 11.4). Rejected: `variance_importances_`; a method or a separate function taking `X` (e.g. `model.variance_importance(X_test)`).

**When it is computed (13 Dec 2026): always, during `fit`.**
- At the end of `fit` (for a single tree), a hidden method (e.g. `_compute_predictor_importance()`) computes the result from the training data, which is still in memory, and stores it in a hidden attribute; `predictor_importance` returns it (11.4).
- Nothing is kept after `fit`: no training data stays in the model, and a saved model file contains the result but no training rows.
- Always available on a fitted model, including after saving and loading; no switch parameter.
- Algorithm: the smarter version. For predictor j, only rows whose path reaches a split on j are re-routed, from the topmost such split down, for each of j's groups, reusing the fit's in-place row grouping (section 7, limit 5); the rows of all other branches keep their prediction. Runs in compiled code; the (predictor, group) batches run on the thread pool through `_dispatch`.
- Ensembles:
  - bagging with `combining_rule="voting"` or `"highest_mean_probability"` (classifier) or `"mean"` (regressor): the combined prediction is an average of the trees' outputs, so each tree computes its own group means inside its own fit task (in parallel) and the ensemble averages them at the end;
  - bagging with `"highest_probability"` or `"median"`, and boosting (weighted vote / weighted median): the combined prediction cannot be split tree by tree, so it is computed at the end of `fit` over the whole ensemble; the cost grows with the number of trees;
  - the means are over the original training rows (with the user's frequency weights), not over each tree's bootstrap sample.

**Cost (estimate, 12-13 Dec 2026)**, from a scikit-learn tree the size of the 400k-row CHAID tree (about 545 leaves, 20 predictors used, about 170 groups); not measured on fastchaid, and CHAID trees are shallower, so the real cost may be lower:
- naive (one full prediction pass per group): about 5-8 s per tree;
- smarter (above): about 62 full-pass equivalents, about 1.7 s per tree, against about 1.4 s for the CHAID fit itself, so `fit` takes roughly **twice as long on large data** (also inside grid searches); negligible on small data (under about 50k rows).
- Accepted by the owner (13 Dec 2026) in exchange for: no training data kept, nothing to decide when saving, always available.

**Rejected (13 Dec 2026): on demand.** The owner's own earlier design: a property that, on first access, calls a hidden method which computes the result if the model is fitted and keeps it. It keeps `fit` fast, but the model must keep the encoded training data after `fit` (about 1 byte per value, e.g. about 10 MB for 400,000 rows x 24 predictors), and saving a model then means either putting the (encoded) training data into the model file (a data-protection problem for personal data such as loan applicants) or losing the importance after loading if it was not computed before saving. Also rejected: computing during `fit` only when a constructor parameter asks for it.

**Rejected:** the SPSS guide's Monte Carlo estimate (sampling matrices M₁ / M₂ / Nⱼ, a convergence rule over the last 100 iterations, record-value seeds whose formula SPSS does not publish). It estimates the same quantity with noise, needs seeding, iteration and clipping rules the guide leaves unspecified, and could never match SPSS digit for digit anyway.

### 11.3 Background: comparison with scikit-learn (scikit-learn 1.9.1 source, checked 11 Dec 2026)
- **DecisionTree `feature_importances_`** (`Tree.compute_feature_importances`): for each split node, node weight x impurity − left weight x left impurity − right weight x right impurity, summed per feature, divided by the root weight, normalised to sum to 1. Computed from the training fit only.
- **RandomForest `feature_importances_`**: the plain average of each tree's normalised importances, skipping single-node trees, renormalised (all zeros if every tree is a single node). Bootstrap / out-of-bag rows play no part.
- scikit-learn's own documentation warns that these "can be misleading for high cardinality features" and points to permutation importance.

### 11.4 How the importance names are implemented: Proposed
scikit-learn's estimator checks (run in the test suite, section 3) fail if `fit` adds a public attribute whose name does not end with `_` (`check_dont_overwrite_parameters`, verified in scikit-learn 1.9.1). `feature_importance` and `predictor_importance` have no trailing underscore, so they are **read-only properties** defined on the class, not values stored by `fit`:
- `fit` stores the results privately (CSI as `feature_importances_`, the variance-based importance as a private array);
- `feature_importance` returns `feature_importances_`; `predictor_importance` returns the private array;
- before `fit`, both raise scikit-learn's usual "not fitted" error (`NotFittedError`, defined by the library itself when scikit-learn is not installed), so importances exist only on a fitted model.

Properties are not stored in the instance, so the checks pass, and `clone` / `get_params` are unaffected. The hidden result attribute set during `fit` starts with `_`, which the checks allow.

**Saving a model:** both importances are stored on the model at `fit` and saved with it; no training data is kept or saved.

### 11.5 As built (build step 10, 15 Dec 2026)
- `feature_importances_` (CSI) and the private result behind `predictor_importance` are computed at the end of every `fit` (single trees and ensembles), as agreed; `feature_importance` and `predictor_importance` are read-only properties that raise `NotFittedError` before `fit`.
- **Groups (Proposed):** every category / bin code of predictor j that occurs in the training data is its own group. Codes that every tree routes the same way have equal means, and splitting a group into parts with equal means leaves the weighted variance unchanged, so this gives exactly the value of the coarser groups without having to find them.
- **Re-routing:** only rows whose path meets a split on j are re-routed, from their topmost such split (compiled `fc_reroute`); the other rows' contribution does not depend on j's value and cancels in the variance. One task per (tree, predictor) on the thread pool.
- **Ensembles:** for the linear combining rules (voting, SAMME's weighted vote shares, highest mean probability, mean) each tree's part is computed separately and summed; for the others (highest probability, median, AdaBoost's weighted median) the combined prediction is recomputed for every (predictor, code), as agreed.
- **Classifier:** S_j per class, averaged over the classes whose predicted probability varies.
- **Checked** against the brute-force definition (every row predicted with column j set to each value) for single trees (nominal, ordinal, continuous; with frequency weights and missing values) and for every ensemble rule: equal to about 1e-9. CSI checked by hand for both target types and for the ensemble averaging rules.
- **Cost:** about 20% of a single tree's fit (400,000 rows x 20 predictors: 0.7 s of 3.4 s on 2 threads).

## 12. Baseline benchmark: the old prototype vs scikit-learn (11 Dec 2026)
The numbers fastchaid has to beat. Measured on the **old prototype** (the pre-restart Cython code, kept only for experiments), not on fastchaid, which is not written yet. The script (`bench.py`) becomes `tests/test_bench_baseline.py` (section 9.4), so the same comparison is re-run on fastchaid.

### 12.1 Set-up
- **Machine:** cloud workspace, 2 CPU cores, Linux, Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1.
- **Data:** the synthetic Basel-II-style loan data (generator `make_synth_data.py`, seed 20261209), generated at 500,000 rows: 24 predictors (7 nominal, 5 ordinal, 12 continuous; missing values in 4 of them), default rate 8.6%.
- **Split:** the last 100,000 rows are a fixed test set; models train on the first 5,000 / 50,000 / 400,000 rows.
- **Targets:** classification `default_12m`; regression `lgd_pct`.
- **Models:**
  - CHAID tree and Exhaustive CHAID tree, SPSS limits (depth 5, parent 100, child 50, max 1000 nodes); `n_jobs` 1 and 2;
  - CHAID bagging: 10 and 100 trees (100 only up to 50k rows), bootstrap as frequency weights, average probability, trees fitted **one after another** (the prototype has no ensemble code);
  - scikit-learn: DecisionTree with the same limits (depth 5, min split 100, min leaf 50), DecisionTree fully grown, RandomForest 100 trees (`n_jobs` 1 and 2), HistGradientBoosting (defaults, native categorical support).
- **Measures:** fit time, prediction time for the 100,000 test rows; classification: AUC, log loss, Brier score, accuracy; regression: R², RMSE, MAE; leaves for single trees.

### 12.2 Old prototype tests (same day): all passed
- Merge kernel vs pure-Python reference: 6,960 merge problems, 0 different groupings, max relative difference 3.4e-13.
- Bonferroni multipliers match the exact integer formulas.
- Trees: 26 / 27 identical to the reference (structure, labels, p-values, predictions; 1 and 4 threads); the 27th differs only where the reference's p-value underflows to 0.
- Kass Table 2, pickling, repr and the pure-Python fallback: OK.

### 12.3 Classification (default_12m), test set of 100,000 rows

| Training rows | Model | Fit (s) | Predict (s) | AUC | Log loss | Brier | Leaves |
|---|---|---|---|---|---|---|---|
| 5k | CHAID tree | 0.05 | 0.12 | 0.736 | 0.287 | 0.0728 | 29 |
| 5k | Exhaustive CHAID tree | 0.04 | 0.12 | 0.744 | 0.265 | 0.0728 | 21 |
| 5k | CHAID bagging 10 | 0.55 | 1.2 | 0.774 | 0.251 | 0.0697 | |
| 5k | CHAID bagging 100 | 5.2 | 12.0 | **0.782** | **0.249** | 0.0692 | |
| 5k | sklearn tree (same limits) | 0.03 | 0.01 | 0.743 | 0.260 | 0.0717 | 16 |
| 5k | sklearn tree, fully grown | 0.06 | 0.02 | 0.592 | 3.909 | 0.1415 | 423 |
| 5k | sklearn random forest 100 (2 cores) | 0.42 | 0.37 | 0.771 | 0.297 | **0.0688** | |
| 5k | sklearn HistGradientBoosting | 0.24 | 0.33 | 0.774 | 0.266 | 0.0709 | |
| 50k | CHAID tree | 0.28 | 0.13 | 0.771 | 0.255 | 0.0697 | 140 |
| 50k | Exhaustive CHAID tree | 0.24 | 0.13 | 0.776 | 0.250 | 0.0694 | 109 |
| 50k | CHAID bagging 10 | 3.1 | 1.3 | 0.786 | 0.246 | 0.0682 | |
| 50k | CHAID bagging 100 | 31.1 | 12.4 | 0.793 | 0.243 | 0.0677 | |
| 50k | sklearn tree (same limits) | 0.20 | 0.01 | 0.771 | 0.246 | 0.0678 | 28 |
| 50k | sklearn tree, fully grown | 0.72 | 0.02 | 0.585 | 3.829 | 0.1386 | 4,272 |
| 50k | sklearn random forest 100 (2 cores) | 4.5 | 0.64 | 0.781 | 0.278 | 0.0669 | |
| 50k | sklearn HistGradientBoosting | 0.36 | 0.21 | **0.803** | **0.236** | **0.0653** | |
| 400k | CHAID tree (2 cores) | 1.37 | 0.14 | 0.788 | 0.246 | 0.0681 | 545 |
| 400k | Exhaustive CHAID tree | 1.38 | 0.13 | 0.788 | 0.246 | 0.0682 | 498 |
| 400k | CHAID bagging 10 | 13.0 | 1.3 | 0.795 | 0.242 | 0.0675 | |
| 400k | sklearn tree (same limits) | 1.56 | 0.01 | 0.773 | 0.246 | 0.0677 | 32 |
| 400k | sklearn tree, fully grown | 7.2 | 0.04 | 0.588 | 3.886 | 0.1406 | 33,850 |
| 400k | sklearn random forest 100 (2 cores) | 43.1 | 1.24 | 0.785 | 0.273 | 0.0663 | |
| 400k | sklearn HistGradientBoosting | 2.9 | 0.28 | **0.809** | **0.234** | **0.0648** | |

Accuracy is 0.91-0.92 for every sensible model (the default rate is 8.6%), so it does not separate them.

### 12.4 Regression (lgd_pct): speed only
All sensible models reach R² ≈ 0.986, RMSE ≈ 3.0, MAE ≈ 2.4, which is the target's noise floor (the generator builds LGD from the product type plus normal noise with standard deviation 3). Fit quality therefore cannot be compared on this target; a harder regression target is needed.

| Training rows | CHAID tree | Exhaustive CHAID | CHAID bagging 10 | sklearn tree (same limits) | sklearn random forest 100 (2 cores) | HistGradientBoosting |
|---|---|---|---|---|---|---|
| 5k | 0.02 s | 0.02 s | 0.6 s | 0.03 s | 1.9 s | 0.24 s |
| 50k | 0.09 s | 0.10 s | 3.2 s | 0.17 s | 27.0 s | 0.37 s |
| 400k | 0.63 s | 0.61 s | 8.6 s | 1.47 s | 289 s | 1.9 s |

(The fully grown scikit-learn tree overfits: R² 0.971, RMSE 4.36.)

### 12.5 Findings and targets for fastchaid
1. **Fit quality.** Single CHAID trees match or beat scikit-learn's tree with the same limits (AUC 0.788 vs 0.773 at 400k; equal at 50k); Exhaustive CHAID is the best single tree on small data. CHAID bagging beats scikit-learn's random forest in AUC at every size and gives much better probabilities (log loss about 0.24-0.25 vs 0.27-0.30). Gradient boosting is the most accurate model from 50k rows up; fastchaid's boosting (section 10.2) should be compared against it.
2. **Threads did not help the prototype** (`n_jobs=2`: slower at 50k, 0.33 s vs 0.28 s; 16% faster at 400k), because Python drives the tree node by node. This confirms the compiled tree grower and adaptive dispatch (sections 5, 8). **Target:** near-linear speed-up with cores on large fits.
3. **Prediction is the prototype's bottleneck:** about 0.12 s per tree per 100,000 rows regardless of tree size (Python routing), vs 0.01 s for scikit-learn; 100 bagged trees took 12 s to predict. **Target:** compiled prediction (`_native/_predict.pyx`) at scikit-learn's speed or better.
4. **Ensembles ran one tree after another** and still fitted about 3x faster than scikit-learn's random forest at 400k (13 s vs 43 s on 2 cores). **Target:** one task per tree (section 8) on top of that.
5. **Tree size:** with multi-way splits, a depth-5 CHAID tree had 545 leaves vs 32 for scikit-learn's binary tree; depth alone does not keep CHAID trees small (relevant to the documentation and the default limits).
6. **Re-run on fastchaid** with the same data, split and models, plus a harder regression target and a machine with more cores.

### 12.6 Re-run on fastchaid (build step 11, 15 Dec 2026)
Same machine class (cloud workspace, 2 cores, Linux, Python 3.13.18), same data, split and limits; the harder regression target `risk_score` (the default model's linear predictor plus noise, from its own random stream) was added to the generator (`tests/bench_data.py`). Full tables: `docs/performance.md` (generated by `tests/bench_report.py` from `pytest --benchmark` results).
- **Single trees, fit:** 400k rows, classification: 0.81 s (2 threads) vs 1.37 s for the prototype and 2.1 s for scikit-learn's tree with the same limits; same AUC as the prototype (0.788 vs scikit-learn 0.773). Regression (`risk_score`, 400k): R² 0.679 vs 0.653 for scikit-learn's tree.
- **Bagging (probabilities averaged):** 400k rows, 10 trees: 3.5 s (prototype 13 s), AUC 0.795; 100 trees with `max_features="sqrt", feature_scope="node"`: 26 s vs 54 s for scikit-learn's random forest (100 trees), AUC 0.801 vs 0.785, log loss 0.242 vs 0.273. HistGradientBoosting stays the most accurate (AUC 0.809).
- **Prediction:** routing 100,000 rows through a tree takes 0.005 s (scikit-learn's tree: 0.012 s including its input checks); with fastchaid's encoding of a pandas DataFrame it is 0.07 s, so the encoder now dominates prediction time (to optimise later).
- **Speed-ups made in this step** (results unchanged): input checks no longer loop over categorical columns in Python; binning sorts once; the exact importance follows each re-routed row once for all codes of a predictor, branching at the splits on that predictor (`fc_jweights`), instead of once per code; bootstrap draws without weights are uniform. A 400k-row tree went from 2.4 s to 1.0 s (1 thread); 10-tree bagging from 9.7 s to 3.5 s.
- **Dispatch thresholds (Linux, 2 cores):** about 0.6-0.9 billion row x predictor units per second and thread, pool start-up 0.3 ms, 13 µs per task; built-in values set to `fit=4,000,000`, `big_node=2,000,000`, `batch=250,000`. **Windows** (owner's machine, 16 threads, measured 15 Dec 2026): about 1.1 billion units per second and thread, pool start-up 1.0 ms, 9 µs per task; built-in Windows values `fit=20,000,000`, `big_node=2,000,000`, `batch=200,000`. Every fit above 200,000 units (`INTERRUPTIBLE_WORK`) runs in a helper thread, so Ctrl+C stops it on Windows too.
- **Decided by the owner (15 Dec 2026): the classifier's default stays `combining_rule="voting"` (majority voting), as in SPSS Modeler.** Checked in IBM's documentation: the modeling-nodes guide says ensemble predictions for categorical targets can be combined by voting, highest probability or highest mean probability, voting being the category with the highest probability most often across the base models; IBM's Modeler course material states that voting is the default for categorical targets. The benchmark finding stays documented: with a rare class, vote shares from `predict_proba` rank rows poorly (AUC 0.59-0.64 here, against 0.795 with `"highest_mean_probability"`), so the user guide recommends `"highest_mean_probability"` when probabilities matter, and the benchmarks use it for probability-based scores.
- **Boosting, continuous target** is the slowest model (400k rows: 23-27 s for 10 rounds), because AdaBoost's weighted median is not linear, so the exact importance recomputes the combined prediction for every predictor code.
- Threads: 2 cores give 1.2-1.3x on single trees (encoding and parts of the importance are sequential) and 1.5x on bagging; a machine with more cores is still needed for the near-linear target.

## 13. Release: 0.1.0 published (18 Dec 2026)

**fastchaid 0.1.0 is on PyPI** (https://pypi.org/project/fastchaid/), published by the release workflow from the tag `0.1.0` (pushed by the owner) after the owner approved the `pypi` environment. 16 files: 15 wheels (Windows x64, Linux x64, Linux ARM; CPython 3.12, 3.13, 3.14, 3.14t, 3.13t) and the source archive, each with a signed attestation; requires Python >= 3.12. A TestPyPI dry run of the same files succeeded first (18 Dec 2026). Classifiers at release: Development Status 3 - Alpha; Windows and Linux (macOS dropped for now); Free Threading 2 - Beta; topics Artificial Intelligence and Information Analysis.

### 13.1 Licence (BSD-3-Clause, 14 Dec 2026)
*(Last changed: 15 Dec 2026)*

- **BSD-3-Clause**, the licence of numpy, scipy, scikit-learn and pandas. Anyone may use, change and redistribute fastchaid, including in closed commercial software (e.g. at banks), as long as they keep the copyright notice and licence text; the owner's name may not be used to endorse their products.
- Files: `LICENSE` at the repository root (full text); in `pyproject.toml`, `license = "BSD-3-Clause"` and `license-files = ["LICENSE"]` (the current packaging standard, an SPDX expression); the licence is included in every wheel and source archive.
- Sources: the algorithms come from Kass (1980), Biggs, de Ville & Suen (1991) and the IBM SPSS Modeler Algorithms Guide; they are cited in `docs/references.md`, and no text or code from the SPSS guide or other packages is copied.
- Rejected: MIT (practically the same freedoms, without the no-endorsement clause), Apache-2.0 (adds a patent grant, longer, changed files must be marked), GPL / LGPL (copyleft; many companies avoid it, and it does not fit the scikit-learn ecosystem).
- Copyright notice: **"Copyright (c) 2026, TheInexorable"** (15 Dec 2026).

### 13.2 Versioning (15 Dec 2026)
*(Last changed: 17 Dec 2026)*

- **Semantic versioning, MAJOR.MINOR.PATCH, starting at 0.1.0.** 0.x while the API may still change (a MINOR bump may then change the API); PATCH = bug fixes only; **1.0.0** once the API is declared stable; after that, a breaking change bumps MAJOR.
- The first release 0.1.0 contains: single trees (CHAID, Exhaustive CHAID; nominal, ordinal, continuous targets), ensembles (bagging, boosting), CSI and `predictor_importance`.
- **Single source: `pyproject.toml`** (`version = "0.1.0"` under `[project]`). `fastchaid.__version__` reads it from the installed package metadata (`importlib.metadata.version("fastchaid")`); `meson.build` does not repeat it. A release is one commit that changes this line and adds the `changelog.md` section, then a git tag `0.1.0`: the version exactly, with no `v` in front (the owner's choice, 17 Dec 2026).
- Rejected: starting at 1.0.0 (declares the API stable before anyone has used it); calendar versions (say when, not whether something breaks); version taken from the git tag (needs a git-based tool, odd versions for untagged builds).

### 13.3 Continuous integration, wheels and publishing (15 Dec 2026; publishing changed by the owner on 16 Dec 2026)
*(Last changed: 23 Dec 2026)*

- **No test runs on push or pull requests.** Tests run on the owner's machine and inside the release workflow.
- **Release workflow** (`.github/workflows/release.yml`, 16 Dec 2026):
  - run by hand (Actions tab -> release -> Run workflow): builds and tests every wheel and the source archive, **publishes nothing to PyPI** (the publish job runs only for a pushed tag, also when a tag is picked for a manual run);
  - run by hand with the option "testpypi" ticked: also uploads the same files to **TestPyPI** (environment `testpypi`, its own trusted publisher), a dry run of the upload step before a real release (owner's decision, 18 Dec 2026). A version can be uploaded to TestPyPI only once; files already there are skipped;
  - every checkout uses `persist-credentials: false`, so GitHub's access token is not left in the checked-out repository (as in the Python Packaging User Guide's example);
  - pushing a version tag (the version exactly, e.g. `1.0.1` or `0.2.0rc1`; no `v`): builds and tests again, checks that the tag equals the version in `pyproject.toml`, then publishes to PyPI.
- **Prebuilt wheels: Windows x64; Linux x64 and Linux ARM** (manylinux, built natively on GitHub's x64 and ARM runners; musllinux is skipped). **No macOS wheels:** macOS users install from the source archive, which needs a C compiler (Apple's command-line tools).
- **Python builds:** CPython 3.12, 3.13, 3.14 and free-threaded 3.14t with cibuildwheel 4, which runs the test suite against each wheel; free-threaded 3.13t with cibuildwheel 3.x (cibuildwheel 4 dropped it), built without its test run because there are no scipy wheels for 3.13t. cibuildwheel 3.4.1, the last 3.x release, deprecated these 3.13t builds and warns at every run; removing the `cpython-freethreading` setting would stop them. **The owner decided to keep the 3.13t wheels, with the warning (17 Dec 2026).** 3.15 once final (section 1b).
- **Publishing: PyPI Trusted Publishing** (chosen by the owner, 16 Dec 2026): PyPI trusts the workflow itself, so no token is stored anywhere. PyPI's trusted-publisher settings: project `fastchaid`, owner `theinexorable`, repository `fastchaid`, workflow `release.yml`, environment `pypi`. PyPI then accepts uploads only from the workflow's `publish` job, which runs in the `pypi` environment.
- **GitHub environment `pypi`:** the repository is public since 17 Dec 2026. The environment has the owner as required reviewer ("Prevent self-review" off, as he is the only maintainer) and allows only tags matching `[0-9]*` (tags that start with a digit).
- **Owner's rule:** nothing is uploaded to PyPI or TestPyPI, tagged or released without his explicit approval.
- **Consequences (applied to the sections concerned):** macOS is source-only (section 4); the dispatch thresholds are measured on Windows and Linux, and macOS uses the Linux values (sections 8, 9.4); the docs safeguard is a checklist step (section 9.5).
- **Superseded (15 Dec 2026 plan):** local releases with `twine` from the owner's machine, Linux wheels through Docker, and a TestPyPI dry run.

### 13.4 Release checklist: Proposed (16 Dec 2026; replaces the 15 Dec checklist for local releases)
1. Update `version` in `pyproject.toml` and the release's section of `docs/changelog.md`.
2. Run the test suite (`pytest`), including the doctests in docstrings and `docs/` pages.
3. Run the benchmarks (`pytest --benchmark`); regenerate `docs/performance.md`; check for slowdowns against the previous release.
4. Build the docs with warnings treated as errors.
5. Run the release workflow by hand (build only); check that every wheel built and passed its tests, and that the source archive passed `twine check`.
6. **Only with the owner's explicit approval:** tag the release commit with the version exactly (e.g. `0.1.0`) and push the tag; the workflow builds, tests and publishes (after the owner's approval in the `pypi` environment).
7. Install from PyPI in a clean environment and import it.

---

## Open items
- **SPSS default size limits (section 3b):** SPSS Modeler may express the minimum parent and child sizes as percentages of the sample (2% / 1%) rather than 100 / 50 cases. Unverified.
- **Known gaps:** the 3.13t wheels are built without their test run; no hosted documentation site; with pandas input, encoding dominates prediction time (section 12.6).
