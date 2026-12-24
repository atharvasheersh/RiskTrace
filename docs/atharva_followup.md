# RiskTrace Steps 7–12 follow-up

This follow-up uses the frozen official snapshot and annual development folds from 2012
through 2020. Previously reported final-test results remain the reference for that study.
All new training, graph checks and explanation replays use development data.

## Handoff inventory

The local project tree contained the work allocations and prior RiskTrace artifacts.
The following collaborator inputs were not located. No version can be assigned to them.

| Input from Ayush | Dependent work |
|---|---|
| Discrepancy ledger and source-backed collection | Resolve proposed changes to labels, eligibility, ratios and history in Step 7 |
| Independent logistic and XGBoost runner, keyed predictions and configurations | Cross-implementation agreement in Steps 8 and 9 |
| Calibration results and tabular explanations | Independent model comparison and manuscript integration in Steps 11 and 12 |
| Alert-explanation prototype and experiment specification | Integration and equal-budget objective comparison in Step 10 |
| Source-backed case analysis | Financial interpretation and author review in Step 12 |

## Graph and explanation comparison

Graph edges point from a selected source's message to the target's aggregation.
Financial neighbors are ranked by squared distance between contemporaneous,
training-standardized ratios. The state control prioritizes matching states with
deterministic bank-ID tie breaking. The random control selects neighbors with a seed
for each snapshot. All three restrict non-self neighbors to active banks and include
a self slot. Forecast evaluation assumes the shared reporting lag documented in the
data contract. Actual historical publication vintages remain unverified.

The existing comparisons address whether contemporaneous graph aggregation adds
value over the own-bank GRU and whether financial neighbors outperform the state and
random controls. Static GAT also provides a comparison without recurrent state.
The models use their existing selected configurations, so numerical differences
describe the tested pipelines and cannot isolate an architectural effect from all
configuration differences. The follow-up uses those comparisons without adding a
new hyperparameter search.

```mermaid
flowchart LR
    E[Same valid raw financial edit] --> Z[Recompute ratios using frozen preprocessing]
    Z --> A[Use original neighbors]
    Z --> B[Rebuild feature-derived neighbors]
    A --> H1[Replay affected target state]
    B --> H2[Replay affected target state]
    S[Same weights and pre-edit state] --> H1
    S --> H2
    H1 --> R[Compare rankings, probabilities and alert decisions]
    H2 --> R
```

For prototype integration, provide the development fold, seed, row ID, forecast
origin, target and score scale, objective, threshold and how it was chosen, ranked
explanation units, budget, and random controls. Submit enough code and environment
information to reproduce the ranking. Compare objectives on matched records and at
equal budgets within the same explanation unit. A feature group and a graph edge
are unlike units. The present audit quantifies the existing financial-edit comparison.

## Results and scope

| Step | Status | Evidence and remaining dependency |
|---|---|---|
| 7 | Partial | Verified 51,339 official rows, 190,255 frozen memberships and all 10 training transforms. No raw-field conflicts surfaced. Review of Ayush's proposed corrections awaits the ledger. |
| 8 | Partial | Refit 27 selected GRU fold/seed combinations. Maximum absolute prediction difference was 1.12e-8. Repository logistic and XGBoost predictions align on every validation key, date and label. Ayush's independent runner and outputs remain outstanding. |
| 9 | Completed for existing controls | Verified 108 graph checkpoint forecasts, graph fingerprints and snapshot edges. Maximum absolute prediction difference was 1.49e-8. The saved comparisons resolve the current development question without a new ablation. |
| 10 | Partial | Replayed current and one-quarter historical edits on the eight lowest-hash validation rows per report quarter, across the model seeds and a state-control seed. All 36 selected local-to-full comparisons agreed and the state control had zero paired gaps. Integrating Ayush's alert prototype awaits its code and specification. |
| 11 | Completed for available outputs | Produced paired uncertainty, year and seed tables. Of 500 crossed institution/year draws, 20 had undefined AP. Ayush's outputs are needed for any extension to his methods. |
| 12 | Review draft prepared | Updated the editable manuscript, reproduced frozen inference and manuscript figures in a clean locked environment, and assembled the review checklist and local research package. Ayush's contributions, venue verification and both author approvals remain pending. |

The same 26,104 validation rows contain 17 positive quarters for six distinct
failed banks. GRU can use the eligible own-bank history while the tabular models
use the current report. The comparability table records forecast rows that
start or reset GRU state. XGBoost achieved average precision of 0.2042, compared
with 0.0684 for static GAT and 0.0601 for GAT plus GRU. The temporal graph
detected four development failures and XGBoost six at their respective pooled,
validation-selected thresholds. The temporal graph had a slightly lower Brier
score. These are retrospective development comparisons and include the data
used to choose the thresholds.

For seed 11, current edits changed the top group in 65 of 268 complete audits
and changed the paired threshold decision in 6 of 287 cases with valid edits.
One-quarter edits changed the top group in 67 of 256 complete audits and the
threshold decision in 5 of 280 cases with valid edits. These counts describe the
hash sample and previously fixed pooled development thresholds. Threshold
disagreement is between the two counterfactual predictions. The remaining seed
and lag counts and mean absolute probability gaps are in the denominator table.

For GAT plus GRU versus XGBoost, the paired AP difference was -0.1441 and the
2.5th to 97.5th percentiles among defined draws were about -0.547 to 0.253.
Weights multiply resampled counts of connected CERT/RSSD institution clusters
and report years and are shared across models. AP percentile ranges condition on
draws with a positive outcome and have no established nominal coverage here.
Seed metrics use a shared family threshold to describe sensitivity, not
uncertainty across banking populations. The findings leave the original
held-out warning conclusion intact.

## Closest methods

| Method and source | Inputs, target and evaluation | Relationship to RiskTrace |
|---|---|---|
| [CF3, sections IV and V](https://arxiv.org/html/2503.06441v1) | Company knowledge graphs, jointly learned evidence edges and layer-level feature masks. Evaluates factual and counterfactual evidence subgraphs. | Explicitly couples features and graph reconstruction. RiskTrace measures the paired consequences of a specific bank-record edit under deterministic feature and temporal dependencies. |
| [GInX-Eval](https://arxiv.org/abs/2309.16223) | Graph inputs and ranked explanation edges. Uses degradation and fine-tuning plus EdgeRank to evaluate removed information and rankings. | Direct overlap in concerns about intervention validity. RiskTrace holds the forecast weights fixed to compare the response to the same edit. |
| [Robust Fidelity, section 3.2](https://arxiv.org/html/2310.01820v2) | Graph classifier and explanatory subgraph. Uses stochastic partial edge removals to reduce the effects of distribution shift in fidelity evaluation. | Evaluates edited graphs with a pretrained predictor. RiskTrace contrasts two choices about the construction of a graph after a raw financial edit and replays historical state. |
| [Deconfounding to Explanation Evaluation](https://arxiv.org/html/2201.08802) | Explanatory subgraphs and generated graph completions with front-door adjustment for evaluation. | Addresses the distribution of evaluation inputs. RiskTrace applies a recorded deterministic similarity rule and reports invalid interventions. |

The evidence supports a scoped empirical audit of dependency handling. These
comparisons do not establish research priority, causal spillovers, or the
financial usefulness of the alert differences.

## Numerical evidence

| Claim group | Saved source and selector |
|---|---|
| Source, membership and preprocessing coverage | `07_integration.json` and `07_fold_checks.csv` |
| GRU and graph replication counts and maximum errors | Row counts and maximum `max_abs_error` in `08_gru_fits.csv` and `09_checkpoint_checks.csv` |
| Common development population and predictive comparison | `09_matched_comparisons.csv`, named model rows |
| Replay checks and case counts | `10_full_replay_checks.csv` row count and maximum error. Sum the denominator counts by family, seed and lag in `10_denominators.csv`. |
| Paired AP uncertainty and undefined draws | `11_paired_uncertainty.csv` with `family=gat_gru` and `metric=average_precision` |

## Reproduction commands

Restore the exact snapshot as described in [the package instructions](reproduction_and_package.md).
Steps 8–11 also use the original development seed predictions and checkpoints under
`results/cache/`. The local follow-up ZIP includes these required inputs.
After cloning its history bundle, copy both `preserved_data/data` and
`preserved_data/results` as described in the archive README. Install the locked environment and
run the following from the repository root.

```powershell
foreach ($step in 7..11) {
    uv run --locked python scripts/atharva_followup.py $step
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
uv run --locked python scripts/build_manuscript.py
```

The base manuscript reproduction and this development follow-up answer different
questions. The former checks the previously saved outcomes and figures. The latter
refits the selected GRU and replays saved development graph models and the financial
audit. Per-step output files are in `results/atharva_followup/`.

The working manuscript is available in `paper/manuscript/main.tex` and
`paper/manuscript/manuscript.md`. The tracked PDF named
`RiskTrace_Manuscript_Draft.pdf` records the earlier working draft. Use the editable
sources for the follow-up review and the checklist in
`paper/submission/atharva_author_review.md` for author and venue gates.
