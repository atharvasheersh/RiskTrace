# Task 2: independent replication of the baselines

**Result: both baselines reproduce in all nine folds.** One fold (2012) was run and checked
first, then the rest. The runner is separate from the original training code but uses the same
approved folds, frozen preprocessing and selected configurations.

| Model | Largest difference from saved forecast | Reason |
|---|---:|---|
| Logistic regression | 1.0e-16 | Rounding when the reference was saved to CSV |
| XGBoost (seeds 11, 29, 47) | 3.2e-8 | Reference averaged seeds in float32; this runner uses float64. The difference is 0 in float32 |

The tolerance was 1e-6. Per-fold values are in `comparison_by_fold.csv`. This repeats the same
data, features and design, so it does not validate those choices.

## Were training labels known at each origin?

Yes. In every fold, no training report was unavailable, no 12-month outcome window was still
open, and no failure fell after the origin. The smallest margin was 90 days
(`label_observability.csv`).

## Finding: the logistic solver stops early

The reference `lbfgs` fit stops before the optimum of its own objective. Two other solvers
(a Newton method written here and scikit-learn's `newton-cholesky`) agree within 5e-8 and
reach a lower objective in every fold.

- Largest probability difference: 0.036 (2020 fold).
- Largest coefficient difference: 0.46.

| Solution | Average precision | Brier | 1% threshold | Positive quarters alerted | Failed banks detected |
|---|---:|---:|---:|---:|---:|
| Reference | 0.1967 | 0.000729 | 0.01184 | 14/17 | 6/6 |
| Exact optimum | 0.1989 | 0.000728 | 0.01162 | 14/17 | 6/6 |

The conclusions do not change, and the frozen model should stay as it is. The paper should not
rely on exact values of individual logistic coefficients.
