# Alert-explanation prototype: experiment specification

Author: Ayush Sinha. Written and committed before any prototype result was computed.
Status: exploratory, development data only (annual folds 2012–2020).

**Target agreement:** the allocation asks for the prediction target to be agreed with
Atharva before implementation. No agreement is on record. Target B below is a proposal.
Atharva should confirm or change it before any result is used in the paper.

## Problem

The existing edge mask explains the class predicted at a 0.5 cut-off. Failure
probabilities almost never reach 0.5, so it explains *nonfailure* for every bank, including
those the system flags. Operational alerts use thresholds near 0.01.

## Model and records

- Model: the selected GAT plus GRU (`k3`), refitted per fold with seeds 11, 29 and 47 by the
  original training code. The seed mean must match the saved development predictions.
- Alert: probability above the seed threshold already locked in
  `docs/final_analysis_plan.json`. No threshold is estimated here.
- Primary records: every development forecast that raises an alert, for each seed.

## Targets compared

| Code | Edge-mask objective | Role |
|---|---|---|
| A | Cross-entropy to the class predicted at 0.5 | Existing objective |
| B | Cross-entropy of sigmoid(logit p − logit threshold) to the alert decision | **Proposed target** |
| C | −log p, the failure class | Secondary: failure risk without a threshold |

All three share the original 30 Adam steps, learning rate 0.1, size penalty 0.005 and
entropy penalty 0.1.

Controls at the same budget: attention weight, single-edge deletion ranking, and random
choice, computed exactly as the mean over every subset. Each bank has three non-self
edges, so the best subset can also be found by enumeration. It is an upper bound.

## Budgets and measures

Budgets are one and two of the three edges. The self slot is always kept. Earlier recurrent
state is held fixed, because only current-quarter edges are explained.

- **Necessity:** fall in failure log-odds when the chosen edges are deleted. Also the share
  of alerts that clear.
- **Sufficiency:** change in failure log-odds when only the chosen edges are kept. Also the
  share of alerts that persist.

B is expected to beat A on these measures partly by construction, since they are measured on
the scale B optimizes. The informative questions are how large the gain is, and whether B
beats the random, attention and single-deletion controls.

## Success rule

Call B *promising* only if, at budget one, mean necessity exceeds both A and random for all
three seeds and each bank-clustered 95% bootstrap interval excludes zero. Otherwise report
that it did not meet the rule. Either way the finding stays exploratory.

## Financial-group probe

For the same alerts, replace one group (capital, asset mix or credit quality) with a matched
donor's ratios, using the original validity rules.

- Existing ranking: largest absolute probability change.
- Alert ranking: largest fall in log-odds.
- Random control: mean over the three groups.

Ranking on one donor and scoring on the same donor would be circular. Groups are therefore
ranked with donor 1 and scored with a different donor 2. Response curves move each group
25%, 50%, 75% and 100% of the way to donor 2. Graph links are rebuilt after each edit, and
the retained-graph result is reported beside it.

## Checks

1. Refitted seed means match the saved predictions within 1e-6.
2. The local calculation reproduces the full-model probability for every record.
3. Model parameters are unchanged after explanation.
4. Deleting no edges, or moving 0% toward a donor, changes nothing.

## Not claimed

Edges are ratio similarities, not exposures between banks. Clearing a model alert is not
evidence that a bank became safer. The inspected 2022–2025 test is not used.
