# Task 6: case notes and error analysis

**Result: the baselines detect losses that have already reached reported equity or loan
quality. They miss failures driven by deposit runs, unrealized securities losses or
misreported accounts.** The matched banks illustrate differences; they do not prove causes.

Three kinds of evidence are kept apart below: **[R]** reported values, **[M]** saved model
output, and **[S]** a later official review, which was not available when forecasting. Page
numbers are PDF pages.

## Identity checks

Every failed bank's certificate links to one failure-list record. Two points need care:

- **Republic Bank (27332, Pennsylvania)** is the bank the reviews call Republic First Bank. It
  failed on 2024-04-26. **First Republic Bank (59017, California)** is a different bank and
  failed on 2023-05-01.
- National Republic Bank of Chicago (916) is abbreviated in its reports. Poppy Bank (57903) was
  formerly First Community Bank.

## Matched banks at the last forecast report

2022Q4 for the first three pairs, 2023Q4 for the last. **[R]** and **[M]**

| Bank | Assets ($bn) | Equity / assets | Securities / assets | Noncurrent loans | Uninsured deposits* | Logistic | XGBoost |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Silicon Valley Bank** | 209.0 | 7.4% | 56.1% | 0.19% | 93.9% | 0.05% | 0.03% |
| M&T | 200.3 | 12.2% | 12.2% | 2.28% | 47.2% | 0.01% | 0.01% |
| **Signature Bank** | 110.4 | 7.3% | 23.7% | 0.32% | 89.7% | 0.26% | 0.06% |
| First Citizens | 109.2 | 9.1% | 17.6% | 0.97% | 32.2% | 0.09% | 0.01% |
| **First Republic Bank** | 212.6 | 8.2% | 14.9% | 0.07% | 67.7% | 0.22% | 0.02% |
| Discover | 129.6 | 8.7% | 9.5% | 1.14% | 7.1% | 0.18% | 0.04% |
| **Republic Bank** | 5.9 | 1.8% | 40.5% | 0.67% | 51.5% | **8.25%** | 0.43% |
| Poppy Bank | 5.9 | 9.1% | 22.2% | 1.28% | 28.7% | 0.07% | 0.02% |

\* Share of domestic deposits; not a model input. Alert thresholds are 1.18% (logistic) and
0.79% (XGBoost), so only logistic flags Republic Bank. Figure:
`results/ayush_case_studies/figures/matched_pairs.png`.

### Are the controls good?

The proposed pairs reproduce from their rule: same charter class, closest total assets.
Size alone is a weak match.

- **M&T** is the least similar of the four candidates on the five model ratios. Its reported
  assets also grew 30% in the year.
- **First Citizens** is the closest on ratios, but it bought Silicon Valley Bank's assets in
  March 2023 [[1]](#sources). Its reported assets rose 97% the next quarter, so it was not
  separate from these events.
- **Discover** is the closest of only three candidates for First Republic, but it is a card
  lender with 7% uninsured deposits.
- **Poppy Bank** ranks 31st of 133 on ratios. Bank of Tampa (21031), Star Financial Bank (27235)
  and Exchange Bank (8468) are closer, though about half the size.

These are suggestions only. Changing a control after seeing results needs agreement.

## The four test-period failures

**Silicon Valley Bank, failed 2023-03-10.** Low noncurrent loans and a large securities book
both reduced the logistic score (−0.20 and −1.50 log-odds) **[M]**. The Federal Reserve review
points to those securities, rising rates and uninsured deposits. Over $40 billion left on March
9, and more than $100 billion was expected to follow (p. 18) **[S]** [[2]](#sources). The model
read the securities as safe.

**Signature Bank, failed 2023-03-12.** The review blames insufficient liquidity and contingency
funding during a run (p. 4) and says the bank was well capitalized (p. 3) **[S]**
[[3]](#sources). The five ratios do not measure deposit concentration.

**First Republic Bank, failed 2023-05-01.** Noncurrent loans were 0.07% **[R]**. The review cites
contagion, a deposit run, uninsured deposits and interest-rate exposure (p. 4), with an
estimated $15.6 billion loss **[S]** [[4]](#sources).

**Republic Bank, failed 2024-04-26.** The one detected case. Logistic was above its threshold
in every report from 2022Q2, and equity of 1.8% added 7.3 log-odds at the last one **[M]**. The review says the bank could no longer hold its securities to maturity and had to
recognize the losses (p. 19). Unrealized losses were $556 million at the end of 2023 (p. 20)
**[S]** [[5]](#sources), against reported equity of $105 million **[R]**.

## The six development failures

| Bank (failed) | First warning, logistic / XGBoost | What the reported ratios showed | Later review |
|---|---:|---|---|
| Citizens First National (2012-11-02) | 156 / 156 days | Equity 3.1%, noncurrent 16.7% | None found |
| First National, Edinburg (2013-09-13) | 288 / 288 | Equity fell from 9.3% to 5.6% in 18 months | Aggressive growth in commercial real estate loans; undue influence by the former chairman (p. 6) [[6]](#sources) |
| National Republic, Chicago (2014-10-24) | 329 / 329 | Noncurrent loans reached 41.8% | None found |
| Doral (2015-02-27) | 363 / 182 | Equity 6.2–8.8%; noncurrent 12–14% | Weak underwriting; $286 million of tax assets excluded from regulatory capital (p. 3) [[7]](#sources) |
| First NBC (2017-04-28) | 58 / 58 | Equity 9.5%, then −3.4% one quarter later | Receivables misreported (p. 16); 2015 restatement (p. 2) [[8]](#sources) |
| Guaranty (2017-05-05) | 340 / 340 | Equity below 3% for years | Relaxed underwriting, poor risk management (p. 6) [[9]](#sources) |

Warnings here use the retrospective threshold. See [Task 3](baseline_evaluation.md).

### Missed warnings

- **First NBC, three quarters, both models.** Scores were 0.25–0.31% (logistic) and 0.12–0.13%
  (XGBoost) while reported equity was about 9.5%. The collapse appears only in the 2016Q4 report.
  Forecasts cannot see problems the accounts do not yet show.
- **Doral, two quarters, XGBoost only.** Scores were 0.33% and 0.78% against a 0.79% threshold, so
  the second was a near miss. Reported equity was still 8.6–8.8% in both quarters.

### False alarms

| Type (260 quarters per model) | Logistic | XGBoost |
|---|---:|---:|
| Bank did fail, but outside the 12-month window | 28 (4 banks) | 26 (4 banks) |
| No recorded failure, equity below 5% | 43 (13) | 43 (13) |
| No recorded failure, noncurrent loans above 10% | 65 (17) | 54 (13) |
| No recorded failure, neither sign | 124 (51) | 137 (47) |

- About half have a visible weakness or a later failure. The rest are not explained by these
  two signs.
- Alarms repeat: TIAA FSB alone gives 18 and 20, and Guaranty Bank 16 for each model.
- "No recorded failure" does not mean healthy. A weak bank may be sold or recapitalized, and this
  dataset does not record that.
- The models share 212 of their alerts; 62 are logistic only and 60 XGBoost only.

## Limits

- Reviews were written after each failure. They explain it in hindsight and are not evidence
  that a forecast was possible.
- Pairs are not a causal design, and four cases cannot support a rate.
- 2022Q4 values come from FDIC's December 2026 version. The five model ratios are unchanged.
- No primary failure review was found for CERT 3731 or 916.

## Sources

1. FDIC, First Citizens purchase of Silicon Valley Bridge Bank: https://www.fdic.gov/news/press-releases/2023/pr23023.html
2. Federal Reserve, Silicon Valley Bank review, 2023-04-28: https://www.federalreserve.gov/publications/files/svb-review-20230428.pdf
3. FDIC OIG, EVAL-24-02, Signature Bank: https://www.fdicoig.gov/sites/default/files/reports/2023-12/EVAL-24-02.pdf
4. FDIC OIG, EVAL-24-03, First Republic Bank: https://www.fdicoig.gov/sites/default/files/reports/2023-12/EVAL-24-03.pdf
5. FDIC OIG, EVAL-2025-01, Republic First Bank: https://www.fdicoig.gov/sites/default/files/reports/2024-11/EVAL-2025-01%20Material%20Loss%20Review%20of%20Republic%20First%20Bank.pdf
6. Treasury OIG, OIG-14-033, First National Bank, Edinburg: https://oig.treasury.gov/system/files/Audit_Reports_and_Testimonies/OIG14033.pdf
7. FDIC OIG, AUD-15-007, Doral Bank: https://fdicoig.gov/sites/default/files/reports/2022-08/15-007AUD.pdf
8. FDIC OIG, AUD-18-002, First NBC Bank: https://www.fdicoig.gov/sites/default/files/reports/2022-08/18-002AUD.pdf
9. Treasury OIG, OIG-18-034, Guaranty Bank: https://oig.treasury.gov/system/files/Audit_Reports_and_Testimonies/OIG-18-034.pdf
