# Parallelism

`n_jobs` sets the threads: `-1` (default) all cores, `None` or `1` none,
`-2` all but one, a positive number that many. Threads come from Python's
standard library; the compiled code releases the GIL, and free-threaded
Python builds are supported.

**The result never depends on `n_jobs`:** every path adds numbers in the same
order, and ensembles give each tree its own random stream.

How the work is spread:

- small fits run in one compiled call, without starting threads;
- large trees are grown level by level: the nodes of a level are tested in
  parallel, big nodes one predictor per thread (and in row chunks when there
  are fewer predictors than threads); once the rest is small, it finishes in
  one compiled call;
- bagging grows one tree per thread when there are at least as many trees
  as threads; boosting rounds are sequential, with threads inside each tree;
- prediction and the importance run in blocks on threads.

**Nested parallelism:** inside other parallel code, such as
`GridSearchCV(n_jobs=4)` or `cross_val_score(n_jobs=4)`, set `n_jobs=1` on
the estimator, so the two levels do not compete for the cores.

**Ctrl+C** stops a long fit within about a second.
