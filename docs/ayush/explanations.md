# Task 4: logistic contributions against TreeSHAP

**Result: both models lean mainly on equity, but they often disagree on the rest.** On a
sample chosen without looking at outcomes, they name the same top feature for 68% of records.

## Checks

- Both methods are on the log-odds scale. Contributions plus the baseline equal the forecast
  within 1e-5 for every record.
- TreeSHAP matches a brute-force Shapley calculation within 1e-4 on the checked records.
- Ratios use the frozen training-only standardization of each fold.
- The sample is picked by hashing record identifiers: 1,152 records, 667 banks.

## Agreement

| Records | Same top feature | Rank correlation | Same sign |
|---|---:|---:|---:|
| Hash sample (1,152) | 68% | 0.54 | 63% |
| Logistic alerts (274) | 67% | 0.55 | 72% |
| XGBoost alerts (272) | 71% | 0.54 | 75% |
| Positive quarters (17, six banks) | 82% | 0.82 | 66% |

The two models measure contributions from different baselines. Centering both on the sample
mean changes the figures: 62% on the sample, 81% and 80% on alerts, 65% on positive quarters.
**Agreement rates therefore depend on the baseline and should be reported with it.**

| Mean absolute contribution (hash sample) | Logistic | TreeSHAP |
|---|---:|---:|
| Equity / assets | 1.52 | 1.45 |
| Noncurrent / gross loans | 0.24 | 1.20 |
| Securities / assets | 0.31 | 0.16 |
| Net loans / assets | 0.13 | 0.18 |
| Cash / assets | 0.13 | 0.14 |

XGBoost uses noncurrent loans about five times as strongly. Its seeds also differ from one
another: in the 2020 fold, seed 11 shares its top feature with the others for only 70–72% of
records, against at least 95% in earlier folds.

## Plausible examples

- **National Republic Bank of Chicago, 2013Q4** (failed 2014-10-24). Equity was 2.9% of assets
  and noncurrent loans 42% of loans. Both methods rank equity first and noncurrent loans second.
- **First NBC Bank, 2016Q4** (failed 2017-04-28). Equity was −3.4% and noncurrent loans 14.6%.
  Both methods point to the same two ratios.

## Misleading examples

- **MetLife Bank, 2012Q4** (no failure). Logistic gives 45.4%, XGBoost 0.6%. Loans were only
  5% of assets, so a 75% noncurrent ratio describes a very small book. Logistic still adds 5.4
  log-odds for it. This is the only example with a ratio outside its training range.
- **Beal Bank USA, 2018Q4** (no failure). Equity of 42% of assets gives a logistic contribution
  of −21.7. The value is within the training range but very unusual, and a straight line keeps
  growing there. TreeSHAP levels off near −2.
- **Guaranty Bank, 2012Q4 and 2013Q2.** These are among the highest-scored records without a
  failure within 12 months. The bank did fail, in May 2017. The explanation was reasonable; the
  label window was short.
- **Cash ratio.** Its logistic coefficient moves from +0.18 (2012) to −0.31 (2020), so
  "more cash lowers risk" is not a stable finding.

## Reading the results

Contributions explain what the model computed. They do not show why a bank failed, or what
would have saved it. The ratios are also related to one another, so credit can shift between them.
