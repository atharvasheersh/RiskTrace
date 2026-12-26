"""Task 6: entity checks, matched-bank tables and error analysis.

    python -m risktrace_ayush.case_studies

The four 2023-2024 failures use only forecasts and weights that were already frozen and
published in the repository. They are described, never re-scored or used to choose anything.
All error counts come from development data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .check_data import current_records
from .common import (FEATURES, ROOT, derive, development, preprocessing, provenance, read_json, spec, standardize, write_csv,
                     write_json)
from .evaluate import MAIN, load, threshold_for

OUTPUT = ROOT / "results/ayush_case_studies"
PAIRS = {"24735": "588", "57053": "11063", "59017": "5649", "27332": "57903"}
CONTEXT = ["uninsured_domestic_ratio", "not_available_for_sale_share"]


def prepare():
    manifest = read_json(ROOT / "data/manifests/ayush_sources.json")
    panel = derive(current_records(manifest), spec())
    # SC mixes held-to-maturity at cost with available-for-sale at fair value.
    panel["not_available_for_sale_share"] = 1 - panel.SCAF / panel.SC.where(panel.SC > 0)
    record = next(m for m in manifest if m["endpoint"] == "failures")
    failures = pd.DataFrame([r["data"] for r in read_json(ROOT / record["frozen_path"])["data"]])
    failures["CERT"] = failures.CERT.astype(str)
    return panel, failures


def entities(panel, failures, banks):
    rows = []
    for cert in banks:
        g, f = panel.loc[panel.CERT.eq(cert)], failures.loc[failures.CERT.eq(cert)]
        rows.append(dict(CERT=cert, names_in_reports=" | ".join(g.NAME.unique()), rssd_ids=" | ".join(map(str, g.RSSDID.unique())),
                         states=" | ".join(g.STALP.unique()), charter_classes=" | ".join(g.BKCLASS.unique()),
                         first_report=g.report_date.min().date(), last_report=g.report_date.max().date(),
                         failure_list_name=f.NAME.iloc[0] if len(f) else None, failure_date=f.FAILDATE.iloc[0] if len(f) else None,
                         failure_type=f.RESTYPE1.iloc[0] if len(f) else None, receivership_number=f.FIN.iloc[0] if len(f) else None,
                         name_matches_failure_list=bool(f.NAME.iloc[0] == g.NAME.iloc[-1]) if len(f) else None))
    return pd.DataFrame(rows)


def similar_names(panel, words=("REPUBLIC",)):
    f = panel.loc[panel.NAME.str.contains("|".join(words))]
    return f.groupby(["CERT", "NAME"]).agg(states=("STALP", lambda s: "|".join(s.unique())), first_report=("report_date", "min"),
                                           last_report=("report_date", "max"), peak_assets_thousands=("ASSET", "max")).reset_index()


def matched_tables(panel, predictions, threshold):
    """Values at the last pre-failure report, with their percentile among all eligible banks that quarter."""
    wide, long = [], []
    model = read_json(ROOT / "artifacts/models/logistic/seed_11/model.json")
    prep = preprocessing()["final"]
    for failed, control in PAIRS.items():
        date = panel.loc[panel.CERT.eq(failed) & panel.row_id.isin(predictions["logistic"].index), "report_date"].max()
        quarter = panel.loc[panel.report_date.eq(date)]
        for cert, role in [(failed, "failed"), (control, "proposed control")]:
            r = quarter.loc[quarter.CERT.eq(cert)]
            z = standardize(r, prep)[0] * np.array(model["coefficients"])
            p = 1 / (1 + np.exp(-(z.sum() + model["intercept"])))
            if abs(p - predictions["logistic"].loc[r.row_id.iloc[0]]) > 1e-9:
                raise ValueError("Saved forecast does not reproduce from the frozen model")
            r = r.iloc[0]
            year_ago = panel.loc[panel.CERT.eq(cert) & panel.report_date.eq(date - pd.DateOffset(years=1))]
            wide.append(dict(pair=failed, role=role, CERT=cert, name=r.NAME, report_date=date.date(), assets_millions=r.ASSET / 1e3,
                             asset_growth_1y=r.ASSET / year_ago.ASSET.iloc[0] - 1 if len(year_ago) else None,
                             net_income_ytd_millions=r.NETINC / 1e3, **{f: r[f] for f in FEATURES + CONTEXT},
                             **{f"{m}_probability": float(s.loc[r.row_id]) for m, s in predictions.items()},
                             **{f"{m}_alert": bool(s.loc[r.row_id] > threshold[m]) for m, s in predictions.items()},
                             **{f"logistic_contribution_{f}": v for f, v in zip(FEATURES, z)}))
            for f in FEATURES + CONTEXT:
                long.append(dict(pair=failed, role=role, CERT=cert, name=r.NAME, report_date=date.date(), field=f, value=r[f],
                                 percentile=100 * (quarter[f] <= r[f]).mean(), banks=len(quarter),
                                 model_input=f in FEATURES))
    return pd.DataFrame(wide), pd.DataFrame(long)


def control_review(panel):
    """Reproduce the proposed controls, then list closer balance-sheet matches under the same size and charter rule."""
    prep, rows = preprocessing()["final"], []
    failures = {c: d for c, d in zip(PAIRS, ["2023-03-10", "2023-03-12", "2023-05-01", "2024-04-26"])}
    for failed, proposed in PAIRS.items():
        date = pd.Timestamp("2023-12-31" if failed == "27332" else "2022-12-31")
        q = panel.loc[panel.report_date.eq(date) & panel.usable_financials]
        r = q.loc[q.CERT.eq(failed)].iloc[0]
        c = q.loc[q.BKCLASS.eq(r.BKCLASS) & q.ASSET.between(r.ASSET / 2, r.ASSET * 2) & ~q.CERT.isin(PAIRS)].copy()
        c["size_distance"] = np.abs(np.log(c.ASSET / r.ASSET))
        target = standardize(q.loc[q.CERT.eq(failed)], prep)[0]
        c["mix_distance"] = np.sqrt(((standardize(c, prep) - target) ** 2).sum(1))
        c["uninsured_gap"] = c.uninsured_domestic_ratio - r.uninsured_domestic_ratio
        c = c.sort_values(["size_distance", "CERT"]).reset_index(drop=True)
        if c.CERT.iloc[0] != proposed:
            raise ValueError("The proposed control does not reproduce from the stated rule")
        c["size_rank"], c["mix_rank"] = c.index + 1, c.mix_distance.rank().astype(int)
        later = panel.loc[panel.report_date.eq(date + pd.offsets.QuarterEnd(1))].set_index("CERT").ASSET
        for x in c.loc[c.size_rank.eq(1) | c.mix_rank.le(3)].itertuples():
            rows.append(dict(failed_CERT=failed, failed_name=r.NAME, failure_date=failures[failed], candidates=len(c), CERT=x.CERT, name=x.NAME,
                             proposed=x.CERT == proposed, size_rank=x.size_rank, balance_sheet_rank=x.mix_rank,
                             assets_ratio=x.ASSET / r.ASSET, balance_sheet_distance=x.mix_distance, uninsured_share_gap=x.uninsured_gap,
                             asset_change_next_quarter=later.get(x.CERT, np.nan) / x.ASSET - 1))
    return pd.DataFrame(rows)


def development_errors(panel, failures):
    """Every development alert on a non-failure window and every missed positive quarter."""
    dates = pd.to_datetime(failures.set_index("CERT").FAILDATE)
    dates = dates[~dates.index.duplicated()]
    info = panel.set_index("row_id")
    alerts, missed, both = [], [], {}
    for family in ["logistic", "xgboost"]:
        f = load(family)
        tau = threshold_for(f.probability[f.y.eq(0)], MAIN)
        f = f.join(info[["NAME", "ASSET", *FEATURES]], on="row_id").assign(family=family, threshold=tau, alert=f.probability > tau)
        f["later_failure"] = f.CERT.map(dates)
        f["days_to_failure"] = (f.later_failure - f.availability_date).dt.days
        f["within_quarter_percentile"] = 100 * f.groupby("report_date").probability.rank(pct=True)
        both[family] = f.set_index("row_id").alert
        false = f.loc[f.alert & f.y.eq(0)].copy()
        false["kind"] = np.select(
            [false.later_failure.notna(), false.equity_ratio < .05, false.noncurrent_ratio > .10],
            ["bank failed later, outside the 12-month window", "no recorded failure, equity below 5% of assets",
             "no recorded failure, noncurrent loans above 10%"], "no recorded failure, neither flag")
        alerts.append(false)
        missed.append(f.loc[~f.alert & f.y.eq(1)])
    keep = ["family", "row_id", "CERT", "NAME", "report_date", "probability", "threshold", "within_quarter_percentile", "days_to_failure",
            "later_failure", *FEATURES]
    alerts, missed = pd.concat(alerts), pd.concat(missed)
    summary = alerts.groupby(["family", "kind"]).agg(false_alarm_quarters=("row_id", "size"), banks=("CERT", "nunique")).reset_index()
    by_bank = alerts.groupby(["family", "CERT"]).agg(name=("NAME", "last"), false_alarm_quarters=("row_id", "size"),
                                                    first=("report_date", "min"), last=("report_date", "max"),
                                                    kinds=("kind", lambda s: " | ".join(sorted(s.unique()))),
                                                    highest_probability=("probability", "max")).reset_index()
    overlap = dict(both=int((both["logistic"] & both["xgboost"]).sum()), logistic_only=int((both["logistic"] & ~both["xgboost"]).sum()),
                   xgboost_only=int((~both["logistic"] & both["xgboost"]).sum()))
    return alerts[[*keep, "kind"]], missed[keep], summary, by_bank.sort_values(["family", "false_alarm_quarters"], ascending=[True, False]), overlap


def trajectories(panel, failures):
    """Reported ratios and both forecasts for the six development failures, up to two years before failure."""
    rows, forecasts = [], {f: load(f).set_index("row_id").probability for f in ["logistic", "xgboost"]}
    positive = load("logistic").query("y == 1").CERT.unique()
    for cert in positive:
        day = pd.Timestamp(failures.loc[failures.CERT.eq(cert), "FAILDATE"].iloc[0])
        g = panel.loc[panel.CERT.eq(cert) & (panel.report_date > day - pd.DateOffset(years=3))]
        for r in g.itertuples():
            rows.append(dict(CERT=cert, name=r.NAME, report_date=r.report_date.date(), days_before_failure=(day - r.report_date).days - 60,
                             failure_date=day.date(), net_income_ytd_thousands=r.NETINC, **{f: getattr(r, f) for f in FEATURES},
                             uninsured_domestic_ratio=r.uninsured_domestic_ratio,
                             **{f"{k}_probability": v.get(r.row_id, np.nan) for k, v in forecasts.items()}))
    return pd.DataFrame(rows)


def figures(percentiles, path, thresholds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, gray, ink, grid = "#257de0", "#f47230", "#9c9c9c", "#666666", "#e4e4e4"
    names = {"equity_ratio": "Equity / assets", "cash_ratio": "Cash / assets", "loan_ratio": "Net loans / assets",
             "securities_ratio": "Securities / assets", "noncurrent_ratio": "Noncurrent / gross loans",
             "uninsured_domestic_ratio": "Uninsured deposits*", "not_available_for_sale_share": "Securities not AFS*"}
    short = {"24735": "Silicon Valley Bank", "57053": "Signature Bank", "59017": "First Republic Bank", "27332": "Republic Bank",
             "588": "M&T", "11063": "First Citizens", "5649": "Discover", "57903": "Poppy"}
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), sharey=True, layout="constrained")
    order = list(names)[::-1]
    for ax, (pair, g) in zip(axes, percentiles.groupby("pair", sort=False)):
        for i, f in enumerate(order):
            a = g.loc[g.field.eq(f)].set_index("role").percentile
            ax.plot([a["failed"], a["proposed control"]], [i, i], color=grid, lw=2, zorder=1)
        for role, color in [("proposed control", gray), ("failed", blue)]:
            s = g.loc[g.role.eq(role)].set_index("field").percentile.loc[order]
            ax.scatter(s, range(len(order)), s=52, color=color, edgecolor="white", zorder=3,
                       label=f"{short[g.loc[g.role.eq(role), 'CERT'].iloc[0]]} ({'failed' if role == 'failed' else 'control'})")
        ax.axhline(1.5, color=ink, lw=.8, ls=":")
        ax.set(xlim=(-3, 103), xlabel="Percentile among banks that quarter")
        ax.set_yticks(range(len(order)), [names[f] for f in order])
        ax.set_title(short[pair], fontsize=11)
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.18))
        ax.grid(axis="x", color=grid, lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("* Not a model input. AFS: available for sale. Values are for the last report before failure.", fontsize=8, color=ink)
    save(fig, "matched_pairs")
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True, sharey=True, layout="constrained")
    for ax, (cert, g) in zip(axes.flat, path.groupby("CERT", sort=False)):
        g = g.loc[g.days_before_failure.between(0, 730)]
        for family, color, label in [("logistic", blue, "Logistic regression"), ("xgboost", orange, "XGBoost")]:
            ax.plot(-g.days_before_failure, 100 * g[f"{family}_probability"], marker="o", lw=2, color=color, label=label)
            ax.axhline(100 * thresholds[family], color=color, lw=.9, ls="--")
        ax.axvspan(-365, 0, color="#000000", alpha=.04, lw=0)
        ax.set_yscale("log")
        ax.set_title(f"{g['name'].iloc[0]}\nfailed {g.failure_date.iloc[0]}", fontsize=9)
        ax.grid(color=grid, lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.supylabel("Forecast probability of failure (%, log scale)", fontsize=9)
    fig.supxlabel("Days before failure when the report became available. Dashed: retrospective 1% alert thresholds. Shaded: the 12-month target window.",
                  fontsize=8, color=ink)
    save(fig, "development_failures")


def save(fig, name):
    import matplotlib.pyplot as plt
    directory = OUTPUT / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png", dpi=160, metadata={"Software": None})
    plt.close(fig)


def main():
    panel, failures = prepare()
    _, _, _, dataset = development()
    selected = read_json(ROOT / "results/predictive/selected_models.json")
    families = ["logistic", "xgboost", "gat_gru"]
    predictions = {f: pd.read_csv(ROOT / f"results/final_evaluation/{f}_predictions.csv.gz").set_index("row_id").probability for f in families}
    threshold = {f: selected[f]["threshold"] for f in families}
    path = trajectories(panel, failures)
    ids = entities(panel, failures, [*PAIRS, *PAIRS.values(), *path.CERT.unique()])
    wide, long = matched_tables(panel, predictions, threshold)
    controls = control_review(panel)
    alerts, missed, summary, by_bank, overlap = development_errors(panel, failures)
    write_csv(ids, OUTPUT / "entity_verification.csv")
    write_csv(similar_names(panel), OUTPUT / "similar_names.csv")
    write_csv(wide, OUTPUT / "matched_banks.csv")
    write_csv(long, OUTPUT / "matched_percentiles.csv")
    write_csv(controls, OUTPUT / "control_review.csv")
    write_csv(alerts, OUTPUT / "development_false_alarms.csv")
    write_csv(missed, OUTPUT / "development_missed_quarters.csv")
    write_csv(summary, OUTPUT / "false_alarm_kinds.csv")
    write_csv(by_bank, OUTPUT / "false_alarm_banks.csv")
    write_csv(path, OUTPUT / "development_failure_trajectories.csv")
    write_json(OUTPUT / "alert_overlap.json", overlap)
    figures(long, path, {f: threshold_for(load(f).query("y == 0").probability, MAIN) for f in ["logistic", "xgboost"]})
    provenance(OUTPUT, "python -m risktrace_ayush.case_studies",
               dict(pairs=PAIRS, thresholds=threshold, use_of_test_period="saved forecasts and frozen weights described only"),
               ["CERT links every failed bank to one failure record; the only name difference is an abbreviation (CERT 916)", "Saved case forecasts reproduce from the frozen logistic model",
                "Proposed controls reproduce from the stated matching rule"],
               ["2022Q4 financial values are the December 2026 vintage; the model ratios are unchanged from the freeze",
                "Merger and acquisition history needs a structure source"], dataset)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    for t in [ids, wide.T, controls, summary, by_bank.groupby("family").head(12), missed]:
        print(t.to_string(), "\n")
    print(overlap)


if __name__ == "__main__":
    main()
