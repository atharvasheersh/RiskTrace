# Task 3: calibration and early warning of the baselines

**Result: both models rank risk far better than chance, but both overstate it.** They flag all
six failed banks at a retrospective 1% false-alarm threshold. Under a rule usable at the time,
they detect two of the three banks that can be evaluated. Six failures are too few to rank the
models.

## Denominators

| Item | Count |
|---|---:|
| Development forecasts, 2012–2020 | 26,104 bank-quarters, 1,213 banks |
| Negative quarters (false-alarm denominator) | 26,087, from 1,212 banks |
| Positive quarters (quarter-recall denominator) | 17 |
| Distinct failed banks (event-recall denominator) | 6 |

One failing bank gives up to four positive quarters. Those are repeated views of one event.

## Ranking and probability quality

| | Logistic regression | XGBoost |
|---|---:|---:|
| Average precision (chance is 0.00065) | 0.197 | 0.204 |
| 95% bank-bootstrap interval | 0.066–0.396 | 0.050–0.519 |
| Brier score (constant prevalence scores 0.000651) | 0.000729 | 0.000660 |
| Failures expected / observed (positive quarters) | 49.5 / 17 | 35.1 / 17 |

Neither model beats a constant forecast on Brier score. That constant uses the observed rate
in hindsight, so it is a reference and not a usable forecast. In the reliability plot, all 17
logistic positives, and 16 of 17 for XGBoost, fall in the highest-risk tenth.

## Warnings at the pooled 1% threshold (retrospective)

An alert means the probability is above the threshold, set as the lowest value that keeps
pooled false alarms at or below 1%.

| | Logistic regression | XGBoost |
|---|---:|---:|
| Threshold | 0.01184 | 0.00794 |
| False-alarm quarters | 260 (0.997%) from 74 banks | 260 (0.997%) from 66 banks |
| Positive quarters alerted | 14/17 | 12/17 |
| Failed banks detected | 6/6 | 6/6 |
| Alerts that were correct | 5.1% | 4.4% |
| First warning, median (minimum) | 308.5 (58) days | 235 (58) days |

The 1% average hides a large shift. In 2012 about 5% of negatives were flagged by both models;
from 2016 to 2019 the rate was at most 0.26%. Warning days run from report availability, taken
as 60 days after quarter end, and cannot exceed about 12 months by design.

## A rule that could have been used at the time

Each fold's threshold here uses only earlier forecasts whose 12-month outcomes were complete.
No forecast had matured for 2012 or 2013, so this covers 2014–2020: 20,900 rows, nine positive
quarters and three failed banks.

| Model and rule | False-alarm rate | Positive quarters | Failed banks |
|---|---:|---:|---:|
| Logistic, matured forecasts | 0.17% | 3/9 | 2/3 |
| Logistic, pooled retrospective | 0.36% | 6/9 | 3/3 |
| XGBoost, matured forecasts | 0.16% | 3/9 | 2/3 |
| XGBoost, pooled retrospective | 0.35% | 5/9 | 3/3 |

Thresholds learned in the riskier early years were too strict later, and both models missed
Doral Bank. **The 6/6 result should not be presented as real-time performance.**

## Recalibration

Fitted only on matured earlier forecasts, 2014–2020:

| Brier score | None | Intercept | Intercept and slope | Prior rate only |
|---|---:|---:|---:|---:|
| Logistic regression | 0.000400 | 0.000369 | 0.000371 | 0.000431 |
| XGBoost | 0.000421 | 0.000410 | 0.000419 | 0.000431 |

An intercept shift helps a little. It turns overstatement into slight understatement for
logistic (7.2 expected against 9 observed) and a larger one for XGBoost (4.4 against 9). With
three failed banks this is not enough to recommend a change.

## Limitations

- Only six failures, none after 2017 in these folds.
- The pooled threshold was set on the same forecasts it is scored on.
- Binomial bars in the reliability plot ignore repeated banks; the bootstrap resamples banks.
- The model configurations were selected on these same folds.
