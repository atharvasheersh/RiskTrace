# Ayush's workstream: handoff index

Author: Ayush Sinha. Reviewer for integration and temporal dependency: Atharva (review pending).

All new experiments use development data only (annual folds 2012–2020). The 2022–2025 test
was already examined, so the case studies only describe its saved forecasts. Outputs are kept
apart from the frozen results, and no frozen file was changed.

| Task | Report | Command (`python -m ...`) | Outputs |
|---|---|---|---|
| 1. Data and input checks | [data_checks.md](data_checks.md) | `risktrace_ayush.check_data` | `results/ayush_data_checks/`, `data/ayush/` |
| 2. Baseline replication | [replication.md](replication.md) | `risktrace_ayush.replicate` (`--smoke` for one fold) | `results/ayush_replication/` |
| 3. Calibration and warnings | [baseline_evaluation.md](baseline_evaluation.md) | `risktrace_ayush.evaluate` | `results/ayush_evaluation/` |
| 4. Tabular explanations | [explanations.md](explanations.md) | `risktrace_ayush.explain` | `results/ayush_explanations/` |
| 5. Alert explanation | [specification](alert_experiment_spec.md), [results](alert_prototype.md) | `risktrace_ayush.alert_prototype` | `results/ayush_alert_prototype/` |
| 6. Case studies | [case_studies.md](case_studies.md), [paper draft](../../paper/sections/case_studies_ayush.md) | `risktrace_ayush.case_studies` | `results/ayush_case_studies/` |

## Reproduce

```powershell
uv sync --locked --extra dev
uv run --locked python -m risktrace_ayush.acquire
uv run --locked python -m risktrace_ayush.check_data
uv run --locked python -m risktrace_ayush.replicate --smoke
uv run --locked python -m risktrace_ayush.replicate
uv run --locked python -m risktrace_ayush.evaluate
uv run --locked python -m risktrace_ayush.explain
uv run --locked python -m risktrace_ayush.alert_prototype
uv run --locked python -m risktrace_ayush.case_studies
uv run --locked pytest -q
```

- **Code commit:** `92bba5c` for every result. Each output folder has a `provenance.json` with
  the command, configuration, dataset version, checks and unresolved issues.
- **Dataset:** parent `analysis-v1-15e5448d4a96`; development reports 2010Q1–2020Q4, 31,533
  rows, 1,312 banks, outcomes known to 2026-08-25.

## Unresolved

1. **Alert target:** the allocation asks for agreement with Atharva before implementation. No
   agreement is on record, so the Task 5 target is a proposal.
2. **Revised source data:** FDIC has revised 2022Q4, 2023Q1, 2023Q2 and 2025Q4 since the freeze.
   The full canonical panel can no longer be rebuilt from the live API. Development data are
   unaffected. Atharva should archive the original responses.
3. **Logistic solver:** the reference solver stops before the optimum. See Task 2.
4. **Weak controls:** three of the four proposed matched banks have clear problems. See Task 6.
5. **Missing sources:** no primary failure review was found for two development failures.
