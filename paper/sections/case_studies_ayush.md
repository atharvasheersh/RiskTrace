# Draft section: financial case studies and baseline errors

*Draft by Ayush Sinha for review. Not yet approved by the co-authors and not part of the frozen
manuscript. Evidence and page references: `docs/ayush/case_studies.md`.*

We examine errors of the two tabular baselines in two settings. Error counts come only from
development forecasts (2012–2020). The four failures in the test period are described using
forecasts saved before this analysis; nothing was refitted or selected on them.

**Development errors.** At a retrospective 1% false-alarm threshold, both baselines warned at
least once before all six development failures. They still missed some of the 17 positive
quarters: three for logistic regression and five for XGBoost. All three logistic misses, and
three of the XGBoost misses, belong to First NBC Bank. Its reported equity was about 9.5% of
assets until a single report showed −3.4%, 58 days before failure on our availability
assumption. A later review found misreported receivables and a restatement [FDIC OIG 2017].
Of the 260 false-alarm quarters for each model, 28 (logistic) and 26 (XGBoost) came from banks
that failed later than 12 months. About half showed none of the simple signs we checked.

**Test-period cases.** At the last report before failure, Silicon Valley Bank, Signature Bank
and First Republic Bank had noncurrent loans of 0.07–0.32% of gross loans and equity of 7.3–8.2%
of assets. Neither baseline flagged them. For Silicon Valley Bank, the logistic model treated a
56% securities share as reducing risk. Uninsured deposits, which are not a model input, were
68–94% of domestic deposits at these banks. Official reviews describe deposit runs together with
liquidity or interest-rate weaknesses [Federal Reserve 2023; FDIC OIG 2023a, 2023b]. Republic
Bank differed: reported equity had fallen to 1.8% of assets, and logistic regression flagged it
while XGBoost did not.

**Matched banks.** Each failed bank was compared with the surviving bank of the same charter
class closest in total assets. The pairs show how the balance sheets differed, but matching on
size is weak. First Citizens later acquired Silicon Valley Bank's assets, and Discover has a very
different business. We therefore draw no causal conclusion from the pairs.

**Interpretation.** These cases are consistent with baselines that respond to losses already
visible in capital and loan quality. Whether adding deposit or securities-valuation measures
would improve forecasts is untested here. These cases suggested the idea, so they cannot also be
used to confirm it.
