# Task 1: bank data and model-input checks

**Result: the collection is complete and has no blocking error.** All 807 allocated banks are
present, with 25,822 bank-quarters over 64 quarters. Of these, 25,660 have usable model
inputs, and the count matches the register for every bank.

Run `python -m risktrace_ayush.check_data`. Add `--file <csv>` to check any other collection.
The script exits with status 1 on a blocking problem. Amounts are in USD thousands.

## Discrepancy ledger

`discrepancy_ledger.csv` has one row per bank, quarter and rule (3,310 rows).

| Rule | Severity | Bank-quarters | Banks | Meaning |
|---|---|---:|---:|---|
| `ratio_undefined` | exclude | 162 | 7 | A model ratio cannot be computed; the row is not usable |
| `negative_equity` | review | 23 | 6 | Reported equity is below zero |
| `scale_jump` | review | 97 | 79 | Unusually large change in scale between quarters |
| `shared_rssd` | review | 194 | 7 | One RSSD identifier appears under several certificates |
| `rssd_change` | review | 2 | 2 | Identifier changed: 32541 (2022Q4), 35525 (2015Q4) |
| `deposit_scope` | review | 2 | 1 | Uninsured exceed domestic deposits: 57833 (2021Q4, 2025Q4) |
| `equity_definition` | note | 2,830 | 111 | `EQ` and `EQTOT` differ; the model uses the contract field |

"Review" rows are not proven errors, and none was altered.

## Has the source changed since the freeze?

- 66 of 71 downloaded FDIC responses restore to the exact frozen SHA-256.
- The other five are 2022Q4, 2023Q1, 2023Q2, 2025Q4 and one gap-validation response.
- All 523,974 values compared in unchanged quarters are identical.
- Replaying the frozen logistic model reproduces all 12,783 saved test forecasts, so the
  revisions did not touch the model ratios of any test record.
- Two failures were added after the freeze: Tioga-Franklin Savings Bank (33802, 2026-08-21) and
  Nano Banc (58590, 2026-09-25). They are left out to preserve the frozen outcome cutoff.

## Limitation

FDIC serves current values, not values as first reported. Agreement with the freeze does not
show that a value was available in that form on the original report date.
