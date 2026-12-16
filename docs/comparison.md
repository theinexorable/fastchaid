# Comparison with scikit-learn ensembles

fastchaid's ensembles against scikit-learn's ensemble methods on a real,
larger dataset, scored on both the training rows and held-out test rows.
Settings of the individual models are not listed; models are named by
method and, where relevant, number of trees.

## Adult census income

- **Data:** OpenML "adult" (version 2): 48,842 people, 14 predictors
  (8 categorical), 7.4% of rows with a missing value; target: income above
  $50,000 (23.9% of people).
- **Split:** 80% train (39,073 rows) / 20% test (9,769 rows), stratified,
  seed 666.
- **Metric:** ROC AUC on the train and test rows; gap = train - test (a large
  gap means the model memorises its training rows).
- **Input:** fastchaid reads the categorical columns and missing values
  directly; scikit-learn's models use one-hot encoding, except
  HistGradientBoosting (native categorical support).
- **Machine:** Linux, 2 cores, Python 3.13, fastchaid 0.1.0,
  scikit-learn 1.10; 16 December 2026, with the corrected Exhaustive CHAID
  Bonferroni multipliers (pull request #17).

| Model | Fit (s) | Train AUC | Test AUC | Gap |
|---|---|---|---|---|
| fastchaid bagging, 100 trees (variant A) | 3.23 | 0.939 | **0.910** | 0.028 |
| fastchaid bagging, 100 trees (variant B) | 3.97 | 0.937 | 0.907 | 0.030 |
| fastchaid boosting (variant A) | 3.14 | 0.983 | 0.887 | 0.096 |
| fastchaid boosting (variant B) | 0.51 | 0.907 | 0.885 | 0.022 |
| fastchaid bagging | 0.32 | 0.836 | 0.833 | 0.003 |
| scikit-learn HistGradientBoosting | 0.42 | 0.945 | **0.928** | 0.017 |
| scikit-learn Stacking | 58.95 | 0.950 | 0.928 | 0.022 |
| scikit-learn GradientBoosting | 3.34 | 0.924 | 0.920 | 0.004 |
| scikit-learn Voting | 12.74 | 1.000 | 0.909 | 0.091 |
| scikit-learn Bagging, 100 trees | 42.62 | 1.000 | 0.904 | 0.096 |
| scikit-learn RandomForest | 10.81 | 1.000 | 0.902 | 0.098 |

fastchaid models first, then scikit-learn's, each ranked by test AUC.
