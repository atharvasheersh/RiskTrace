# Task 5: alert-explanation prototype results

**Result: the alert target met the success rule written in advance, but simple single-edge
deletion did better.** This is exploratory development evidence. The target is still
**pending Atharva's agreement**. See the [specification](alert_experiment_spec.md), which was
committed before the prototype ran.

## Why a new target is needed

Every one of the 814 alert records (271, 272 and 271 across the three seeds) is predicted
*nonfailure* at the 0.5 cut-off. The existing objective therefore explains why each flagged
bank looks safe.

## Keeping or deleting one of three edges

Mean fall in failure log-odds when the chosen edge is deleted. Higher is better.

| Method | Seed 11 | Seed 29 | Seed 47 | Alerts cleared |
|---|---:|---:|---:|---:|
| A: predicted class (existing) | −0.227 | −0.131 | −0.115 | 0% |
| Random | −0.050 | −0.028 | −0.015 | 1.9–2.6% |
| Attention | −0.210 | −0.024 | −0.004 | 1.8–3.7% |
| **B: alert decision (proposed)** | **0.117** | **0.090** | **0.115** | **4.4–5.5%** |
| C: failure risk | 0.131 | 0.108 | 0.121 | 4.8–5.5% |
| Single-edge deletion (also the best possible) | 0.170 | 0.162 | 0.159 | 4.8–6.6% |

- B beats A and random in every seed, and each bank-bootstrap 95% interval excludes zero.
- Part of B's gain over A is by construction, as the specification says. Beating random and
  attention is the more informative result.
- B is worse than single-edge deletion in every seed, and that interval also excludes zero.
  With three edges, testing each one is exact, so the learned mask adds nothing here.
- The threshold is not what helps. C, which ignores it, is slightly better than B in two seeds
  and not distinguishable in the third.
- With two edges, B still beats A and random but falls further behind deletion.

**Recommendation:** explain the failure score rather than the predicted class, and use direct
single-edge deletion.

## Financial groups

Groups were ranked with one donor bank and scored with another. Ranking by the fall in
log-odds beat ranking by absolute change in all three seeds with rebuilt graphs (differences
0.18, 0.13 and 0.06). With the graph held fixed, seed 47's interval includes zero. Moving
credit quality fully to the donor's values cleared about 37% of alerts, compared with about 24%
for asset mix and 14% for capital.

## Failure cases (`failure_cases.csv`)

1. **Wrong edge.** In 19% of alerts, B's chosen edge was lowering risk. For Guaranty Bank,
   2013Q3 (seed 47), deleting it raised log-odds by 0.61.
2. **No useful edge.** In 10% of alerts, no single edge supports the alert, so any edge
   explanation would be misleading. These come from the bank's own ratios or its history.
3. **Missed the main edge.** For CERT 15118, 2019Q4 (seed 29), B's edge had an effect of 0.01
   and the best edge 0.72.
4. **Impossible edits.** 249 group probes were skipped because the edit broke an accounting
   constraint, so group results cover fewer alerts (185–194 per seed).

## Checks passed

Refitted forecasts match the saved ones within 2.0e-8. The local calculation matches the full
model within 3.1e-8. Parameters are unchanged after explanation, and empty edits change nothing.

## Limits

Alerts repeat across quarters: 271 alerts come from about 50 banks, and only 11 or 12 precede a
failure within 12 months. Edges are ratio similarities, not lending links. Clearing a model
alert does not mean the bank is safer.
