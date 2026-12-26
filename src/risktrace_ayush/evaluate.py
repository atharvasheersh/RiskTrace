"""Task 3: calibration and early-warning evaluation of the replicated baselines.

    python -m risktrace_ayush.evaluate

Metrics are written from their definitions and cross-checked against scikit-learn in the tests.
Repeated positive quarters and distinct failed banks are always counted separately.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .common import FOLDS, ROOT, development, provenance, write_csv

SOURCE = ROOT / "results/ayush_replication"
OUTPUT = ROOT / "results/ayush_evaluation"
TARGETS = [.005, .01, .02, .05]
MAIN = .01


def average_precision(y, p):
    """Sum of recall increments times precision, evaluated once per distinct score."""
    order = np.argsort(-p, kind="stable")
    y, p = np.asarray(y, float)[order], np.asarray(p)[order]
    last = np.append(np.flatnonzero(np.diff(p)), len(p) - 1)
    hits = np.cumsum(y)[last]
    if hits[-1] == 0:
        return np.nan
    return float(np.sum(np.diff(np.append(0, hits)) / hits[-1] * hits / (last + 1)))


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def threshold_for(negatives, rate):
    """Smallest observed negative score that leaves at most ``rate`` of negatives strictly above it."""
    ordered = np.sort(np.asarray(negatives))
    allowed = int(np.floor(rate * len(ordered) + 1e-9))
    return float(ordered[len(ordered) - 1 - allowed])


def events(frame, alarm):
    """One row per failed bank, however many positive quarters it contributes."""
    rows = []
    for bank, g in frame.assign(alarm=np.asarray(alarm)).loc[frame.y.eq(1).to_numpy()].groupby("CERT"):
        g = g.sort_values("availability_date")
        lead = (g.failure_date - g.availability_date).dt.days
        hit = lead[g.alarm]
        run = g.alarm[::-1].cumprod()[::-1].astype(bool)
        rows.append(dict(CERT=bank, failure_date=g.failure_date.iloc[0].date(), positive_quarters=len(g),
                         alerted_quarters=int(g.alarm.sum()), detected=bool(g.alarm.any()),
                         earliest_possible_days=int(lead.max()),
                         first_alert_days=int(hit.max()) if len(hit) else None,
                         sustained_alert_days=int(lead[run].max()) if run.any() else None,
                         highest_probability=float(g.probability.max())))
    return pd.DataFrame(rows)


def operating_point(frame, alarm):
    y, alarm = frame.y.to_numpy(), np.asarray(alarm)
    e = events(frame, alarm)
    negative_banks = frame.loc[y == 0].groupby("CERT").size()
    false_banks = frame.loc[(y == 0) & alarm, "CERT"].nunique()
    hit = e.detected.sum() if len(e) else 0
    lead = e.first_alert_days.dropna().astype(float) if len(e) else pd.Series(dtype=float)
    return dict(rows=len(frame), negative_quarters=int((y == 0).sum()), false_alarm_quarters=int(((y == 0) & alarm).sum()),
                achieved_false_alarm_rate=float(alarm[y == 0].mean()), banks_with_negative_quarters=len(negative_banks),
                banks_with_false_alarm=int(false_banks), positive_quarters=int(y.sum()),
                alerted_positive_quarters=int(((y == 1) & alarm).sum()),
                quarter_recall=float(alarm[y == 1].mean()) if y.sum() else None,
                failed_banks=len(e), detected_banks=int(hit), event_recall=hit / len(e) if len(e) else None,
                precision_quarters=float(y[alarm].mean()) if alarm.any() else None,
                median_first_alert_days=float(lead.median()) if len(lead) else None,
                minimum_first_alert_days=float(lead.min()) if len(lead) else None)


def reliability(frame, bins=10):
    """Equal-count bins with exact binomial intervals; the bins ignore the outcome."""
    from scipy.stats import beta
    order = frame.probability.rank(method="first")
    b = np.ceil(order / len(frame) * bins).astype(int)
    out = []
    for k, g in frame.groupby(b):
        n, s = len(g), int(g.y.sum())
        out.append(dict(bin=int(k), rows=n, positive_quarters=s, failed_banks=g.loc[g.y.eq(1), "CERT"].nunique(),
                        minimum=g.probability.min(), maximum=g.probability.max(), mean_probability=g.probability.mean(),
                        observed_frequency=s / n, lower=beta.ppf(.025, s, n - s + 1) if s else 0.,
                        upper=beta.ppf(.975, s + 1, n - s)))
    return pd.DataFrame(out)


def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def fit_recalibration(y, p, slope):
    """Maximum-likelihood shift (and slope) of the log-odds. Returns (intercept, slope)."""
    s = logit(p)

    def loss(w):
        m = w[0] + (w[1] if slope else 1.) * s
        return np.sum(np.logaddexp(0, m) - y * m)

    result = minimize(loss, [0., 1.] if slope else [0.], method="BFGS")
    return float(result.x[0]), float(result.x[1]) if slope else 1.


def chronological(frame, origins):
    """Thresholds and recalibration from earlier forecasts whose outcomes had matured."""
    thresholds, calibration, scored = [], [], []
    for fold in FOLDS:
        origin, now = pd.Timestamp(origins[fold]), frame.loc[frame.fold.eq(fold)].copy()
        past = frame.loc[(frame.horizon_end < origin) & (frame.report_date < now.report_date.min())]
        base = dict(fold=fold, origin=origin.date(), mature_rows=len(past), mature_positive_quarters=int(past.y.sum()),
                    mature_failed_banks=past.loc[past.y.eq(1), "CERT"].nunique(),
                    evaluation_rows=len(now), evaluation_positive_quarters=int(now.y.sum()))
        if not len(past):
            thresholds.append(dict(base, threshold=None, status="no matured forecasts"))
            continue
        tau = threshold_for(past.probability[past.y.eq(0)], MAIN)
        now["alarm"], now["threshold"] = now.probability > tau, tau
        thresholds.append(dict(base, threshold=tau, status="estimated", achieved_false_alarm_rate=now.alarm[now.y.eq(0)].mean()))
        now["identity"] = now.probability
        for name, slope in [("intercept", False), ("intercept_slope", True)]:
            a, b = fit_recalibration(past.y.to_numpy(float), past.probability.to_numpy(), slope)
            now[name] = 1 / (1 + np.exp(-(a + b * logit(now.probability))))
            calibration.append(dict(base, method=name, intercept=a, slope=b, brier_raw=brier(now.y, now.probability),
                                    brier_recalibrated=brier(now.y, now[name]), expected_positives_raw=now.probability.sum(),
                                    expected_positives_recalibrated=now[name].sum()))
        now["prior_rate"] = past.y.mean()
        scored.append(now)
    return pd.DataFrame(thresholds), pd.DataFrame(calibration), pd.concat(scored)


def bank_bootstrap(frame, tau, draws=1000, seed=20261224):
    """Resample whole banks. Draws without a failed bank leave AP undefined and are counted."""
    rng = np.random.default_rng(seed)
    codes, banks = pd.factorize(frame.CERT, sort=True)
    y, p = frame.y.to_numpy(float), frame.probability.to_numpy()
    order = np.argsort(-p, kind="stable")
    last = np.append(np.flatnonzero(np.diff(p[order])), len(p) - 1)
    ap, br, fpr = [], [], []
    for _ in range(draws):
        w = np.bincount(rng.integers(len(banks), size=len(banks)), minlength=len(banks))[codes].astype(float)
        hits, total = np.cumsum((w * y)[order])[last], np.cumsum(w[order])[last]
        ap.append(np.nan if hits[-1] == 0 else np.sum(np.diff(np.append(0, hits)) / hits[-1]
                                                       * np.divide(hits, total, out=np.zeros_like(hits), where=total > 0)))
        br.append(np.average((p - y) ** 2, weights=w))
        fpr.append(np.average((p > tau)[y == 0], weights=w[y == 0]))
    rows = []
    for name, v in [("average_precision", ap), ("brier", br), ("false_alarm_rate", fpr)]:
        v = np.array(v)
        ok = v[np.isfinite(v)]
        rows.append(dict(metric=name, draws=draws, undefined_draws=draws - len(ok), lower=np.quantile(ok, .025),
                         upper=np.quantile(ok, .975)))
    return rows


def figures(curves, scored_tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"logistic": "#257de0", "xgboost": "#f47230"}
    names = {"logistic": "Logistic regression", "xgboost": "XGBoost"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True, layout="constrained")
    for ax, (family, t) in zip(axes, curves.items()):
        floor = 1e-5
        ax.plot([floor, 1], [floor, 1], color="#666666", lw=1)
        ax.vlines(t.mean_probability.clip(lower=floor), t.lower.clip(lower=floor), t.upper, color=colors[family], lw=1.5, alpha=.45)
        seen = t.positive_quarters > 0
        ax.scatter(t.mean_probability[seen].clip(lower=floor), t.observed_frequency[seen], s=42, color=colors[family], zorder=3)
        ax.scatter(t.mean_probability[~seen].clip(lower=floor), [floor] * (~seen).sum(), s=42, facecolor="white",
                   edgecolor=colors[family], zorder=3)
        for r in t.loc[seen].itertuples():
            q, b = r.positive_quarters, r.failed_banks
            ax.annotate(f"{q} positive quarter{'s' * (q > 1)}\n{b} failed bank{'s' * (b > 1)}", (r.mean_probability, r.observed_frequency),
                        xytext=(9, -3), textcoords="offset points", ha="left", va="top", fontsize=8, color="#666666")
        ax.set(xscale="log", yscale="log", title=names[family], xlabel="Mean forecast probability in bin")
        ax.grid(color="#e4e4e4", lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Observed failure frequency")
    fig.supxlabel("Ten equal-count bins of 26,104 bank-quarters. Bars: 95% binomial intervals, which ignore repeated banks. "
                  "Hollow: no failures.", fontsize=8, color="#666666")
    save(fig, "reliability")
    fig, ax = plt.subplots(figsize=(7.5, 3.8), layout="constrained")
    for family, t in scored_tables.items():
        t = t.loc[t.achieved_false_alarm_rate.notna()]
        x = t.fold.str[-4:].astype(int)
        ax.plot(x, 100 * t.achieved_false_alarm_rate.astype(float), marker="o", lw=2, color=colors[family], label=names[family])
    ax.axhline(1, color="#666666", lw=1)
    ax.annotate("1% target", (2013.9, 1.03), fontsize=8, color="#666666")
    ax.set(ylabel="Achieved false-alarm rate (%)", xlabel="Forecast year", ylim=(0, 1.15),
           title="False alarms when the threshold uses only matured earlier forecasts")
    ax.grid(axis="y", color="#e4e4e4", lw=.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    save(fig, "chronological_false_alarms")


def save(fig, name):
    import matplotlib.pyplot as plt
    directory = OUTPUT / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png", dpi=180, metadata={"Software": None})
    plt.close(fig)


def load(family):
    f = pd.read_csv(SOURCE / f"{family}_predictions.csv.gz", dtype={"CERT": str},
                    parse_dates=["report_date", "availability_date", "failure_date"])
    keys = ["row_id", "CERT", "report_date", "availability_date", "failure_date", "y", "fold"]
    mean = f.groupby(keys, dropna=False, as_index=False).probability.mean().sort_values("row_id").reset_index(drop=True)
    mean["horizon_end"] = mean.availability_date + pd.DateOffset(months=12)
    return mean


def main():
    _, _, prep, dataset = development()
    origins = {fold: prep[fold]["fit_origin"] for fold in FOLDS}
    summary, points, yearly, lead, curves, chrono, recal, boot, walk = [], [], [], [], {}, {}, [], [], []
    for family in ["logistic", "xgboost"]:
        frame = load(family)
        y, p = frame.y.to_numpy(), frame.probability.to_numpy()
        negatives = p[y == 0]
        tau = threshold_for(negatives, MAIN)
        summary.append(dict(family=family, rows=len(frame), banks=frame.CERT.nunique(), positive_quarters=int(y.sum()),
                            failed_banks=frame.loc[frame.y.eq(1), "CERT"].nunique(), prevalence=y.mean(),
                            average_precision=average_precision(y, p), brier=brier(y, p),
                            brier_of_constant_prevalence=y.mean() * (1 - y.mean()), expected_positive_quarters=p.sum(),
                            threshold_at_1_percent=tau))
        for rate in TARGETS:
            t = threshold_for(negatives, rate)
            points.append(dict(family=family, target_false_alarm_rate=rate, threshold=t, **operating_point(frame, p > t)))
        for fold, g in frame.groupby("fold"):
            yearly.append(dict(family=family, fold=fold, threshold=tau, **operating_point(g, g.probability > tau)))
        lead.append(events(frame, p > tau).assign(family=family, rule="pooled 1% (retrospective)"))
        curves[family] = reliability(frame).assign(family=family)
        table, calibration, scored = chronological(frame, origins)
        chrono[family] = table.assign(family=family)
        recal.append(calibration.assign(family=family))
        lead.append(events(scored, scored.alarm).assign(family=family, rule="matured earlier forecasts"))
        walk.append(dict(family=family, rule="matured earlier forecasts", years="2014-2020", **operating_point(scored, scored.alarm)))
        same = scored.probability > tau
        walk.append(dict(family=family, rule="pooled 1% (retrospective)", years="2014-2020", **operating_point(scored, same)))
        for name in ["identity", "intercept", "intercept_slope", "prior_rate"]:
            walk_row = dict(family=family, method=name, rows=len(scored), positive_quarters=int(scored.y.sum()),
                            failed_banks=scored.loc[scored.y.eq(1), "CERT"].nunique(), brier=brier(scored.y, scored[name]),
                            expected_positive_quarters=float(scored[name].sum()))
            boot_rows = summary[-1].setdefault("recalibration", [])
            boot_rows.append(walk_row)
        boot += [dict(family=family, **r) for r in bank_bootstrap(frame, tau)]
    recalibration = [r for s in summary for r in s.pop("recalibration")]
    write_csv(pd.DataFrame(summary), OUTPUT / "performance.csv")
    write_csv(pd.DataFrame(points), OUTPUT / "operating_points.csv")
    write_csv(pd.DataFrame(yearly), OUTPUT / "yearly_at_pooled_threshold.csv")
    write_csv(pd.concat(lead), OUTPUT / "failed_bank_warnings.csv")
    write_csv(pd.concat(curves.values()), OUTPUT / "reliability.csv")
    write_csv(pd.concat(chrono.values()), OUTPUT / "chronological_thresholds.csv")
    write_csv(pd.DataFrame(walk), OUTPUT / "threshold_rule_comparison.csv")
    write_csv(pd.concat(recal), OUTPUT / "recalibration_by_fold.csv")
    write_csv(pd.DataFrame(recalibration), OUTPUT / "recalibration_summary.csv")
    write_csv(pd.DataFrame(boot), OUTPUT / "bank_bootstrap.csv")
    figures(curves, chrono)
    provenance(OUTPUT, "python -m risktrace_ayush.evaluate",
               dict(target_false_alarm_rates=TARGETS, bins=10, bootstrap_draws=1000, bootstrap_seed=20261224),
               ["Every recalibration and chronological threshold uses outcomes matured before the forecast origin",
                "Distinct failed banks counted separately from positive quarters"],
               ["Six failed banks cannot identify a calibration slope reliably"], dataset)
    print(pd.DataFrame(summary).T.to_string()); print(pd.DataFrame(walk).T.to_string()); print(pd.DataFrame(recalibration).to_string())


if __name__ == "__main__":
    main()
