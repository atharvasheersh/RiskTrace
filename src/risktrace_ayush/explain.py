"""Task 4: logistic contributions against XGBoost TreeSHAP on the same development records.

    python -m risktrace_ayush.explain

Both are reported in log-odds. A logistic contribution is coefficient * standardized ratio, so
its reference point is the training mean. TreeSHAP is path dependent: its reference is the
training-cover-weighted mean margin. Attribution is a description of a model, not a cause.
"""
from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pandas as pd
import xgboost as xgb

from .common import (FEATURES, FOLDS, ROOT, SEEDS, development, hash_sample, member, provenance, read_json, standardize,
                     write_csv)
from .evaluate import MAIN, load, logit, threshold_for

MODELS = ROOT / "results/ayush_replication/models"
OUTPUT = ROOT / "results/ayush_explanations"
PER_QUARTER = 32
NAMES = {"equity_ratio": "Equity / assets", "cash_ratio": "Cash / assets", "loan_ratio": "Net loans / assets",
         "securities_ratio": "Securities / assets", "noncurrent_ratio": "Noncurrent / gross loans"}


def booster(fold, seed):
    model = xgb.Booster()
    model.load_model(MODELS / f"xgboost/{fold}_seed{seed}.ubj")
    return model


def logistic_contributions(z, model):
    return z * np.array(model["coefficients"]), model["intercept"]


def tree_expectation(tree, x, known):
    """Expected leaf value when only ``known`` features follow the record (cover weighted)."""
    if "leaf" in tree:
        return tree["leaf"]
    yes, no = (next(c for c in tree["children"] if c["nodeid"] == tree[k]) for k in ["yes", "no"])
    feature = int(tree["split"][1:])
    if feature in known:
        return tree_expectation(yes if x[feature] < tree["split_condition"] else no, x, known)
    total = yes["cover"] + no["cover"]
    return sum(c["cover"] / total * tree_expectation(c, x, known) for c in [yes, no])


def exhaustive_shap(model, x):
    """Shapley values from all 32 feature subsets, to check the library's TreeSHAP."""
    trees = [json.loads(t) for t in model.get_dump(dump_format="json", with_stats=True)]
    x = np.asarray(x, np.float32)
    n = len(x)
    value = {s: sum(tree_expectation(t, x, set(s)) for t in trees)
             for size in range(n + 1) for s in itertools.combinations(range(n), size)}
    out = np.zeros(n)
    for i in range(n):
        for s in value:
            if i not in s:
                weight = math.factorial(len(s)) * math.factorial(n - len(s) - 1) / math.factorial(n)
                out[i] += weight * (value[tuple(sorted((*s, i)))] - value[s])
    return out


def ranks(a):
    return np.argsort(np.argsort(-np.abs(a), axis=1, kind="stable"), axis=1)


def agreement(a, b):
    """Record-level agreement between two attribution matrices."""
    ra, rb = ranks(a).astype(float), ranks(b).astype(float)
    n = a.shape[1]
    spearman = 1 - 6 * ((ra - rb) ** 2).sum(1) / (n * (n * n - 1))
    return dict(top1_agreement=float((ra.argmin(1) == rb.argmin(1)).mean()), mean_rank_correlation=float(spearman.mean()),
                sign_agreement=float((np.sign(a) == np.sign(b)).mean()))


def main():
    panel, keys, prep, dataset = development()
    rows, scale, seeds, exhaustive, coefficients = [], [], [], [], []
    for fold in FOLDS:
        valid = member(panel, keys, fold, "validation")
        train = member(panel, keys, fold, "train")
        z = standardize(valid, prep[fold])
        raw = valid[FEATURES].to_numpy(float)
        logistic = read_json(MODELS / f"logistic/{fold}.json")
        lc, intercept = logistic_contributions(z, logistic)
        coefficients.append(dict(fold=fold, intercept=intercept, **dict(zip(FEATURES, logistic["coefficients"]))))
        margin = z @ np.array(logistic["coefficients"]) + intercept
        # The same contribution in natural units: coefficient per ratio point times distance from the training mean.
        natural = np.array(logistic["coefficients"]) / prep[fold]["scale"] * (raw - np.array(prep[fold]["mean"]))
        scale.append(dict(fold=fold, model="logistic", seed=11, records=len(valid),
                          max_total_error_log_odds=float(np.abs(lc.sum(1) + intercept - margin).max()),
                          max_standardized_vs_raw_units=float(np.abs(natural - lc).max()),
                          training_mean_contribution=float(np.abs((standardize(train, prep[fold])
                                                                   * logistic["coefficients"]).mean(0)).max()), baseline_log_odds=intercept))
        per_seed = []
        for seed in SEEDS["xgboost"]:
            model, matrix = booster(fold, seed), xgb.DMatrix(z)
            sc = model.predict(matrix, pred_contribs=True).astype(float)
            m = model.predict(matrix, output_margin=True).astype(float)
            p = model.predict(matrix).astype(float)
            per_seed.append(sc)
            scale.append(dict(fold=fold, model="xgboost", seed=seed, records=len(valid),
                              max_total_error_log_odds=float(np.abs(sc.sum(1) - m).max()),
                              max_probability_error=float(np.abs(1 / (1 + np.exp(-m)) - p).max()),
                              baseline_log_odds=float(sc[0, -1])))
        check = hash_sample(valid, 1, "exhaustive").index[:2]
        at = valid.index.get_indexer(check)
        model = booster(fold, 11)
        for i in at:
            exhaustive.append(dict(fold=fold, row_id=valid.row_id.iloc[i],
                                   max_error_log_odds=float(np.abs(exhaustive_shap(model, z[i]) - per_seed[0][i, :5]).max())))
        for a, b in itertools.combinations(range(3), 2):
            seeds.append(dict(fold=fold, seeds=f"{SEEDS['xgboost'][a]} vs {SEEDS['xgboost'][b]}",
                              **agreement(per_seed[a][:, :5], per_seed[b][:, :5])))
        mean = np.mean(per_seed, axis=0)
        low, high = train[FEATURES].min().to_numpy(), train[FEATURES].max().to_numpy()
        part = valid[["row_id", "CERT", "NAME", "report_date", "label_12m", *FEATURES]].copy()
        part["fold"], part["outside_training_range"] = fold, ((raw < low) | (raw > high)).sum(1)
        part["logistic_baseline"], part["xgboost_baseline"] = intercept, mean[:, -1]
        for j, f in enumerate(FEATURES):
            part[f"z_{f}"], part[f"logistic_{f}"], part[f"shap_{f}"] = z[:, j], lc[:, j], mean[:, j]
        rows.append(part)
    records = pd.concat(rows, ignore_index=True)
    for family in ["logistic", "xgboost"]:
        saved = load(family).set_index("row_id")
        records[f"{family}_probability"] = saved.probability.loc[records.row_id].to_numpy()
        records[f"{family}_alert"] = records[f"{family}_probability"] > threshold_for(saved.probability[saved.y.eq(0)], MAIN)
    worst = max(s["max_total_error_log_odds"] for s in scale)
    if worst > 1e-4 or max(e["max_error_log_odds"] for e in exhaustive) > 1e-4:
        raise ValueError("Contribution totals do not reconcile to the model margin")
    L, S = [f"logistic_{f}" for f in FEATURES], [f"shap_{f}" for f in FEATURES]
    sample = hash_sample(records, PER_QUARTER)
    groups = {"hash sample (outcome independent)": sample, "all development records": records,
              "logistic alerts": records.loc[records.logistic_alert], "xgboost alerts": records.loc[records.xgboost_alert],
              "positive quarters": records.loc[records.label_12m.eq(1)]}
    table, compare = [], []
    for name, g in groups.items():
        a, b = g[L].to_numpy(), g[S].to_numpy()
        compare.append(dict(group=name, reference="each model's own baseline", records=len(g), banks=g.CERT.nunique(), **agreement(a, b)))
        # The baselines differ, so also measure both from the mean of the same hash sample.
        compare.append(dict(group=name, reference="mean of the hash sample", records=len(g), banks=g.CERT.nunique(),
                            **agreement(a - sample[L].to_numpy().mean(0), b - sample[S].to_numpy().mean(0))))
        for f in FEATURES:
            table.append(dict(group=name, records=len(g), feature=f,
                              logistic_mean_abs=g[f"logistic_{f}"].abs().mean(), shap_mean_abs=g[f"shap_{f}"].abs().mean(),
                              logistic_mean=g[f"logistic_{f}"].mean(), shap_mean=g[f"shap_{f}"].mean(),
                              logistic_top1_share=(g[L].abs().idxmax(axis=1) == f"logistic_{f}").mean(),
                              shap_top1_share=(g[S].abs().idxmax(axis=1) == f"shap_{f}").mean(),
                              sign_agreement=(np.sign(g[f"logistic_{f}"]) == np.sign(g[f"shap_{f}"])).mean()))
    write_csv(pd.DataFrame(scale), OUTPUT / "scale_checks.csv")
    write_csv(pd.DataFrame(exhaustive), OUTPUT / "exhaustive_shap_check.csv")
    write_csv(pd.DataFrame(seeds), OUTPUT / "seed_agreement.csv")
    write_csv(pd.DataFrame(coefficients), OUTPUT / "logistic_coefficients.csv")
    write_csv(pd.DataFrame(table), OUTPUT / "feature_contributions.csv")
    write_csv(pd.DataFrame(compare), OUTPUT / "method_agreement.csv")
    write_csv(sample.round(10), OUTPUT / "sampled_contributions.csv.gz")
    examples = select_examples(records)
    write_csv(examples, OUTPUT / "example_banks.csv")
    figures(pd.DataFrame(table), sample, examples)
    provenance(OUTPUT, "python -m risktrace_ayush.explain", dict(sample=f"lowest SHA-256(row_id), {PER_QUARTER} per quarter",
               shap="tree path dependent, log-odds, mean of seeds 11/29/47", logistic="coefficient * standardized ratio"),
               [f"Contribution totals equal the model margin (worst error {worst:.2e} log-odds)",
                "TreeSHAP equals exhaustive 32-subset Shapley values on hash-selected records"],
               ["Loan, cash and securities shares nearly sum to one, so credit is split between them arbitrarily"], dataset)
    print(pd.DataFrame(compare).to_string()); print(pd.DataFrame(table).head(5).to_string()); print(pd.DataFrame(coefficients).round(3).to_string())
    print(examples[["rule", "CERT", "NAME", "report_date", "label_12m", "logistic_probability", "xgboost_probability", *L, *S]].round(3).to_string())


def select_examples(r):
    """Examples are chosen by stated rules, never by how convincing the explanation looks."""
    r = r.assign(gap=logit(r.logistic_probability) - logit(r.xgboost_probability))
    picks = []
    for bank, g in r.loc[r.label_12m.eq(1)].groupby("CERT"):
        picks.append(g.sort_values("report_date").tail(1).assign(rule="failed bank, last positive quarter"))
    negative = r.loc[r.label_12m.eq(0)]
    for family in ["logistic", "xgboost"]:
        picks.append(negative.sort_values(f"{family}_probability").tail(1).assign(rule=f"highest-scored record without failure, {family}"))
    picks.append(negative.sort_values("gap").tail(1).assign(rule="largest disagreement, logistic higher"))
    picks.append(negative.sort_values("gap").head(1).assign(rule="largest disagreement, xgboost higher"))
    return pd.concat(picks, ignore_index=True)


def figures(table, sample, examples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, ink, grid = "#257de0", "#f47230", "#666666", "#e4e4e4"
    t = table.loc[table.group.str.startswith("hash")].set_index("feature").loc[FEATURES[::-1]]
    y = np.arange(5)
    fig, ax = plt.subplots(figsize=(7.5, 3.6), layout="constrained")
    ax.barh(y + .17, t.logistic_mean_abs, height=.3, color=blue, label="Logistic contribution")
    ax.barh(y - .17, t.shap_mean_abs, height=.3, color=orange, label="XGBoost TreeSHAP")
    for i, (a, b) in enumerate(zip(t.logistic_mean_abs, t.shap_mean_abs)):
        ax.text(a, i + .17, f" {a:.2f}", va="center", fontsize=8, color=ink)
        ax.text(b, i - .17, f" {b:.2f}", va="center", fontsize=8, color=ink)
    ax.set_yticks(y, [NAMES[f] for f in t.index])
    ax.set(xlabel=f"Mean absolute contribution (log-odds), {len(sample):,} hash-sampled records", title="Which ratios move each model")
    finish(ax, grid, "x")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "mean_absolute_contributions")
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.1), layout="constrained")
    for ax, f in zip(axes, FEATURES):
        ax.scatter(sample[f], sample[f"logistic_{f}"], s=5, alpha=.35, color=blue, label="Logistic", rasterized=True, lw=0)
        ax.scatter(sample[f], sample[f"shap_{f}"], s=5, alpha=.35, color=orange, label="TreeSHAP", rasterized=True, lw=0)
        ax.axhline(0, color=ink, lw=.8)
        ax.set(title=NAMES[f], xlabel="Ratio")
        ax.set_xlim(*sample[f].quantile([.002, .998]))
        finish(ax, grid, "y")
    axes[0].set_ylabel("Contribution (log-odds)")
    axes[0].legend(frameon=False, markerscale=3, fontsize=8)
    save(fig, "contribution_shapes")
    n = len(examples)
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.6), sharey=True, layout="constrained")
    for ax, (_, r) in zip(axes.flat, examples.iterrows()):
        ax.barh(y + .17, [r[f"logistic_{f}"] for f in FEATURES[::-1]], height=.3, color=blue, label="Logistic")
        ax.barh(y - .17, [r[f"shap_{f}"] for f in FEATURES[::-1]], height=.3, color=orange, label="TreeSHAP")
        ax.axvline(0, color=ink, lw=.8)
        outcome = "failed within 12 months" if r.label_12m == 1 else "no failure in 12 months"
        ax.set_title(f"{r.NAME[:30]}\n{r.report_date:%Y-%m-%d}, {outcome}\nLR {r.logistic_probability:.1%}, XGB {r.xgboost_probability:.1%}", fontsize=8)
        ax.set_yticks(y, [NAMES[f] for f in FEATURES[::-1]], fontsize=8)
        finish(ax, grid, "x")
    for ax in axes.flat[n:]:
        ax.axis("off")
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.supxlabel("Contribution (log-odds). Horizontal scales differ between banks.", fontsize=9, color=ink)
    save(fig, "example_banks")


def finish(ax, grid, axis):
    ax.grid(axis=axis, color=grid, lw=.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    import matplotlib.pyplot as plt
    directory = OUTPUT / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png", dpi=150, metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
