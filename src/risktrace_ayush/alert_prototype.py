"""Task 5: explain the operational alert instead of the 0.5 class. See the specification.

    python -m risktrace_ayush.alert_prototype

Specification: docs/ayush/alert_experiment_spec.md. The forecasting model, graph builder and
financial-edit rules are imported unchanged from ``risktrace``; only the target is new.
"""
from __future__ import annotations

import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from .common import FOLDS, ROOT, development, member, provenance, read_json, sha, write_csv, write_json

OUTPUT = ROOT / "results/ayush_alert_prototype"
CACHE = ROOT / "results/cache/ayush_gat_gru"
SEEDS = [11, 29, 47]
STEPS, RATE, SIZE, ENTROPY = 30, .1, .005, .1
OBJECTIVES = ["A_predicted_class", "B_alert_decision", "C_failure_risk"]
FRACTIONS = [0., .25, .5, .75, 1.]


def odds(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def fit(args):
    """Refit one fold and seed with the original trainer; cache weights locally."""
    fold, seed = args
    from risktrace.graph_models import GraphTemporal
    from risktrace.predictive import settings
    from risktrace.temporal import predict_neural, train_neural
    panel, keys, prep, _ = development()
    valid = member(panel, keys, fold, "validation")
    candidate = read_json(ROOT / "results/predictive/selected_models.json")["gat_gru"]["candidate"]
    path = CACHE / f"{fold}_{seed}.pt"
    if path.exists():
        saved = torch.load(path, weights_only=True)
        model = GraphTemporal("gat_gru", candidate["hidden"], candidate["k"], saved["positive_weight"], seed)
        model.load_state_dict(saved["state"])
        model.eval()
        torch.set_num_threads(2)
    else:
        train = member(panel, keys, fold, "train")
        model, _ = train_neural("gat_gru", candidate, seed, train, panel, prep[fold], settings())
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state=model.state_dict(), positive_weight=model.positive_weight), path)
    p = predict_neural(model, panel, valid, prep[fold]).astype(float)
    return explain(model, fold, seed, panel, valid, prep[fold], p)


class Local:
    """Current-quarter computation for a batch of banks, with the earlier state held fixed."""

    def __init__(self, model, seq, states, q, targets):
        self.model = model
        with torch.no_grad():
            self.query = model.project(seq["x"][q, targets])
            self.messages = model.project(seq["x"][q, seq["neighbors"][q, targets]])
            self.valid = seq["edge_valid"][q, targets]
            previous = torch.zeros(len(targets), model.hidden) if q == 0 else states[q - 1, targets].clone()
            self.previous = previous * ~seq["reset"][q, targets, None]

    def log_odds(self, mask=None):
        """Failure log-odds; ``mask`` holds a weight for self and each neighbour."""
        embedding, weights = self.model.attend(self.query, self.messages, self.valid, mask)
        hidden = self.model.cell(embedding, self.previous)
        return self.model.output(hidden).squeeze(-1) - np.log(self.model.positive_weight), weights


def edge_mask(local, objective, tau, alert, original):
    """The original optimizer settings, with the explained quantity as the only difference."""
    n, k = local.valid.shape[0], local.valid.shape[1] - 1
    logits = torch.nn.Parameter(torch.zeros(n, k))
    optimizer = torch.optim.Adam([logits], lr=RATE)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    if objective.startswith("A"):
        target, shift = (original >= 0).float(), 0.
    elif objective.startswith("B"):
        target, shift = alert.float(), float(odds(tau))
    else:
        target, shift = torch.ones(n), 0.
    for _ in range(STEPS):
        optimizer.zero_grad()
        gate = torch.sigmoid(logits)
        margin, _ = local.log_odds(torch.cat([torch.ones(n, 1), gate], 1))
        entropy = -(gate * torch.log(gate.clamp_min(1e-7)) + (1 - gate) * torch.log((1 - gate).clamp_min(1e-7))).mean(1)
        loss = bce(margin - shift, target, reduction="none") + SIZE * gate.mean(1) + ENTROPY * entropy
        loss.sum().backward()
        optimizer.step()
    return torch.sigmoid(logits).detach().numpy()


def subset_values(local, k=3):
    """Log-odds for every subset of kept neighbours; deletion is the complement."""
    n, out = local.valid.shape[0], {}
    with torch.no_grad():
        for size in range(k + 1):
            for kept in itertools.combinations(range(k), size):
                mask = torch.zeros(n, k + 1)
                mask[:, 0] = 1
                mask[:, [i + 1 for i in kept]] = 1
                out[kept] = local.log_odds(mask)[0].numpy().astype(float)
    return out


def edge_rows(local, tau, alert, base, meta):
    k = local.valid.shape[1] - 1
    if k != 3 or not bool(local.valid.all()):
        raise ValueError("The specification assumes three valid neighbours")
    values, everything = subset_values(local, k), tuple(range(k))
    if np.abs(values[everything] - base).max() > 1e-5:
        raise ValueError("Keeping every edge must change nothing")
    original = torch.tensor(base, dtype=torch.float32)
    scores = {o: edge_mask(local, o, tau, alert, original) for o in OBJECTIVES}
    with torch.no_grad():
        scores["attention"] = local.log_odds()[1][:, 1:].numpy()
    without = np.stack([values[tuple(j for j in everything if j != i)] for i in everything], 1)
    scores["single_deletion"] = base[:, None] - without
    cut, rows = float(odds(tau)), []
    for budget in [1, 2]:
        subsets = list(itertools.combinations(everything, budget))
        removed = np.stack([values[tuple(j for j in everything if j not in s)] for s in subsets], 1)
        kept = np.stack([values[s] for s in subsets], 1)
        choice = {}
        for name, score in scores.items():
            top = np.sort(np.argsort(-score, axis=1, kind="stable")[:, :budget], axis=1)
            choice[name] = np.array([subsets.index(tuple(int(v) for v in t)) for t in top])
        choice["best_subset"] = removed.argmin(1)
        index = np.arange(len(base))
        for name, c in choice.items():
            rows.append(meta.assign(method=name, budget=budget, necessity=base - removed[index, c],
                                    sufficiency=kept[index, c] - base, cleared=(removed[index, c] <= cut).astype(float),
                                    retained=(kept[index, c] > cut).astype(float),
                                    chosen=["+".join(map(str, subsets[i])) for i in c]))
        rows.append(meta.assign(method="random", budget=budget, necessity=base - removed.mean(1),
                                sufficiency=kept.mean(1) - base, cleared=(removed <= cut).mean(1),
                                retained=(kept > cut).mean(1), chosen="mean over all subsets"))
    return pd.concat(rows)


def donors(row, candidates):
    """Two distinct matched donors under the original rule, ordered by a hash of the record."""
    pool = candidates.loc[candidates.BKCLASS.eq(row.BKCLASS) & candidates.CERT.ne(row.CERT)
                          & candidates.ASSET.between(row.ASSET / 2, row.ASSET * 2)]
    pool = pool.assign(distance=np.abs(np.log(pool.ASSET / row.ASSET))).sort_values(["distance", "CERT"]).head(8)
    order = sorted(range(len(pool)), key=lambda i: sha(f"{row.row_id}:{pool.CERT.iloc[i]}".encode()))
    return [pool.iloc[i] for i in order[:2]]


def group_rows(model, seq, states, q, group, candidates, prep, tau, base):
    from risktrace.audit import GROUPS, RAW, feature_array, financially_valid, replace_groups
    from risktrace.explanation_eval import edited_probabilities
    cut, rows, curves, skipped = float(odds(tau)), [], [], []
    for (_, row), start in zip(group.iterrows(), base):
        pair = donors(row, candidates)
        ident = dict(row_id=row.row_id, CERT=row.CERT, y=int(row.label_12m))
        if len(pair) < 2:
            skipped.append(dict(ident, reason="fewer than two matched donors"))
            continue
        original, bank = row[RAW].to_numpy(float), seq["ids"].index(row.CERT)
        result, ok = {}, True
        for d, donor in enumerate(pair):
            for name in GROUPS:
                edited = replace_groups(original, donor[RAW].to_numpy(float), (name,))
                if not financially_valid(edited):
                    ok = False
                    break
                path = np.stack([original + f * (edited - original) for f in (FRACTIONS if d else [1.])])
                z = (feature_array(path) - prep["mean"]) / prep["scale"]
                for rebuild in [False, True]:
                    p, _ = edited_probabilities(model, seq, states, q, q, np.repeat(bank, len(path)), z, rebuild)
                    result[d, name, rebuild] = odds(p)
        if not ok:
            skipped.append(dict(ident, reason="edit breaks an accounting constraint"))
            continue
        p0 = 1 / (1 + np.exp(-start))
        for rebuild in [False, True]:
            first = {g: float(result[0, g, rebuild][-1]) for g in GROUPS}
            second = {g: float(result[1, g, rebuild][-1]) for g in GROUPS}
            absolute = max(GROUPS, key=lambda g: abs(1 / (1 + np.exp(-first[g])) - p0))
            signed = max(GROUPS, key=lambda g: start - first[g])
            graph = "rebuilt" if rebuild else "retained"
            for method, g in [("absolute_change", absolute), ("alert_margin", signed)]:
                rows.append(dict(ident, graph=graph, method=method, chosen=g, necessity=start - second[g],
                                 cleared=float(second[g] <= cut)))
            rows.append(dict(ident, graph=graph, method="random", chosen="mean over groups",
                             necessity=start - np.mean(list(second.values())), cleared=np.mean([v <= cut for v in second.values()])))
            for g in GROUPS:
                for f, v in zip(FRACTIONS, result[1, g, rebuild]):
                    curves.append(dict(ident, graph=graph, group=g, fraction=f, change=float(v - start), alert=bool(v > cut)))
    return rows, curves, skipped


def explain(model, fold, seed, panel, valid, prep, p):
    from risktrace.explanation_eval import parameter_hash
    from risktrace.graph_models import prepare_graph
    from risktrace.temporal import sequence
    for weight in model.parameters():
        weight.requires_grad_(False)
    before = parameter_hash(model)
    tau = read_json(ROOT / "docs/final_analysis_plan.json")["seed_alert_thresholds"]["gat_gru"][str(seed)]
    seq = prepare_graph(sequence(panel, prep, valid.report_date.max()), model.kind, model.k, seed)
    with torch.no_grad():
        _, states = model(seq, return_states=True)
    edges, groups, curves, skipped, worst = [], [], [], [], 0.
    frame = valid.assign(probability=p)
    for date, quarter in frame.groupby("report_date"):
        alerts = quarter.loc[quarter.probability > tau]
        if not len(alerts):
            continue
        q = seq["dates"].index(date)
        local = Local(model, seq, states, q, [seq["ids"].index(c) for c in alerts.CERT])
        with torch.no_grad():
            base = local.log_odds()[0].numpy().astype(float)
        worst = max(worst, float(np.abs(1 / (1 + np.exp(-base)) - alerts.probability).max()))
        meta = pd.DataFrame(dict(row_id=alerts.row_id.to_numpy(), CERT=alerts.CERT.to_numpy(), y=alerts.label_12m.to_numpy(int),
                                 probability=alerts.probability.to_numpy(), log_odds_above_threshold=base - float(odds(tau))))
        edges.append(edge_rows(local, tau, torch.ones(len(alerts)), base, meta))
        candidates = panel.loc[panel.report_date.eq(date) & panel.usable_financials & ~panel.already_failed]
        for store, new in zip([groups, curves, skipped], group_rows(model, seq, states, q, alerts, candidates, prep, tau, base)):
            store.extend(new)
    if parameter_hash(model) != before or worst > 1e-6:
        raise ValueError("Local computation or model parameters changed")
    tag = dict(fold=fold, seed=seed)
    empty = pd.DataFrame()
    return dict(tag=tag, threshold=tau, local_error=worst,
                predictions=pd.DataFrame(dict(row_id=valid.row_id.to_numpy(), probability=p)).assign(**tag),
                edges=pd.concat(edges).assign(**tag) if edges else empty, groups=pd.DataFrame(groups).assign(**tag),
                curves=pd.DataFrame(curves).assign(**tag), skipped=pd.DataFrame(skipped).assign(**tag))


def paired_interval(frame, first, second, column, draws=2000, seed=20261224):
    """Mean paired difference with banks resampled as clusters."""
    wide = frame.pivot(index=["row_id", "CERT"], columns="method", values=column)
    d = (wide[first] - wide[second]).reset_index()
    total = d.groupby("CERT")[0].agg(["sum", "size"]).to_numpy(float)
    pick = np.random.default_rng(seed).integers(len(total), size=(draws, len(total)))
    drawn = total[pick].sum(1)
    low, high = np.quantile(drawn[:, 0] / drawn[:, 1], [.025, .975])
    return dict(first=first, second=second, measure=column, records=len(d), banks=len(total),
                difference=float(d[0].mean()), lower=float(low), upper=float(high))


def main():
    _, _, _, dataset = development()
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(fit, [(f, s) for f in FOLDS for s in SEEDS]))
    table = {k: pd.concat([r[k] for r in results], ignore_index=True) for k in ["predictions", "edges", "groups", "curves", "skipped"]}
    mean = table["predictions"].groupby("row_id").probability.mean()
    saved = pd.read_csv(ROOT / "results/predictive/gat_gru_validation.csv.gz").set_index("row_id").probability
    error = float(np.abs(mean - saved.loc[mean.index]).max())
    if len(mean) != len(saved) or error > 1e-6:
        raise ValueError(f"Refitted GAT plus GRU differs from the saved forecasts by {error}")
    e, g = table["edges"], table["groups"]
    measures = ["necessity", "sufficiency", "cleared", "retained"]
    edge_summary = e.groupby(["seed", "budget", "method"]).agg(records=("row_id", "size"), banks=("CERT", "nunique"),
                                                               **{m: (m, "mean") for m in measures}).reset_index()
    group_summary = g.groupby(["seed", "graph", "method"]).agg(records=("row_id", "size"), banks=("CERT", "nunique"),
                                                               necessity=("necessity", "mean"), cleared=("cleared", "mean")).reset_index()
    intervals = []
    for (seed, budget), part in e.groupby(["seed", "budget"]):
        for other in ["A_predicted_class", "random", "attention", "single_deletion", "C_failure_risk"]:
            for m in ["necessity", "sufficiency"]:
                intervals.append(dict(experiment="edges", seed=seed, budget=budget, **paired_interval(part, "B_alert_decision", other, m)))
    for (seed, graph), part in g.groupby(["seed", "graph"]):
        for other in ["absolute_change", "random"]:
            intervals.append(dict(experiment=f"groups, graph {graph}", seed=seed, budget=1, **paired_interval(part, "alert_margin", other, "necessity")))
    intervals = pd.DataFrame(intervals)
    rule = intervals.loc[intervals.experiment.eq("edges") & intervals.budget.eq(1) & intervals.measure.eq("necessity")
                         & intervals.second.isin(["A_predicted_class", "random"])]
    promising = bool((rule.lower > 0).all())
    curve = table["curves"].groupby(["seed", "graph", "group", "fraction"]).agg(
        records=("row_id", "size"), mean_change=("change", "mean"), alert_share=("alert", "mean")).reset_index()
    b = e.loc[e.budget.eq(1) & e.method.eq("B_alert_decision")]
    best = e.loc[e.budget.eq(1) & e.method.eq("best_subset")].set_index(["seed", "row_id"]).necessity
    b = b.assign(best_possible=best.loc[list(zip(b.seed, b.row_id))].to_numpy())
    failures = pd.concat([
        b.loc[b.necessity < 0].sort_values("necessity").head(10).assign(failure="chosen edge was lowering risk"),
        b.assign(shortfall=b.best_possible - b.necessity).sort_values("shortfall").tail(10).assign(failure="missed the most important edge"),
        b.loc[b.best_possible <= 0].sort_values("probability").tail(10).assign(failure="no edge supports the alert")])
    status = dict(rule_met=promising, refit_max_abs_error=error, local_max_abs_error=max(r["local_error"] for r in results),
                  alerts_by_seed={str(s): int((b.seed == s).sum()) for s in SEEDS},
                  alerts_with_failure_by_seed={str(s): int(((b.seed == s) & (b.y == 1)).sum()) for s in SEEDS},
                  alerts_no_single_edge_supports=float((b.best_possible <= 0).mean()),
                  b_lowers_risk_edges=float((b.necessity < 0).mean()),
                  predicted_class_is_nonfailure_for_alerts=float((b.probability < .5).mean()),
                  thresholds={str(r["tag"]["seed"]): r["threshold"] for r in results},
                  skipped_group_probes=table["skipped"].groupby(["seed", "reason"]).size().reset_index(name="records").to_dict("records"),
                  target_agreement="pending confirmation by Atharva")
    write_csv(e, OUTPUT / "edge_cases.csv.gz")
    write_csv(edge_summary, OUTPUT / "edge_summary.csv")
    write_csv(g, OUTPUT / "group_cases.csv.gz")
    write_csv(group_summary, OUTPUT / "group_summary.csv")
    write_csv(intervals, OUTPUT / "paired_differences.csv")
    write_csv(curve, OUTPUT / "response_curves.csv")
    write_csv(table["skipped"], OUTPUT / "skipped_probes.csv")
    write_csv(failures, OUTPUT / "failure_cases.csv")
    write_json(OUTPUT / "status.json", status)
    figures(edge_summary, curve)
    provenance(OUTPUT, "python -m risktrace_ayush.alert_prototype",
               dict(specification="docs/ayush/alert_experiment_spec.md", seeds=SEEDS, steps=STEPS, learning_rate=RATE,
                    size_penalty=SIZE, entropy_penalty=ENTROPY, budgets=[1, 2]),
               [f"Refitted seed means match saved forecasts (max error {error:.2e})", "Local and full-model probabilities agree",
                "Parameters unchanged after explanation"], ["Target not yet confirmed by Atharva"], dataset)
    print(status); print(edge_summary.round(4).to_string()); print(group_summary.round(4).to_string()); print(intervals.round(4).to_string())


def figures(summary, curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, gray, ink, grid = "#257de0", "#9c9c9c", "#666666", "#e4e4e4"
    names = {"best_subset": "Best possible (enumerated)", "single_deletion": "Single-edge deletion", "B_alert_decision": "B: alert decision (proposed)",
             "C_failure_risk": "C: failure risk", "attention": "Attention", "random": "Random", "A_predicted_class": "A: predicted class (existing)"}
    s = summary.loc[summary.budget.eq(1)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
    for ax, column, title, factor in [(axes[0], "necessity", "Fall in failure log-odds when the edge is deleted", 1),
                                      (axes[1], "cleared", "Alerts that clear when the edge is deleted (%)", 100)]:
        for i, method in enumerate(list(names)[::-1]):
            v = s.loc[s.method.eq(method), column] * factor
            color = blue if method.startswith("B") else gray
            ax.plot([v.min(), v.max()], [i, i], color=color, lw=2)
            ax.scatter(v, [i] * len(v), color=color, s=36, zorder=3, edgecolor="white", linewidth=1)
        ax.axvline(0, color=ink, lw=.8)
        ax.set_title(title, fontsize=10)
        ax.set_yticks(range(len(names)), list(names.values())[::-1])
        ax.grid(axis="x", color=grid, lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("One edge out of three. Each dot is one model seed; development alerts only.", fontsize=8, color=ink)
    directory = OUTPUT / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / "edge_objectives.png", dpi=180, metadata={"Software": None})
    plt.close(fig)
    colors = {"capital": blue, "asset_mix": "#f47230", "credit_quality": "#00b894"}
    c = curve.loc[curve.graph.eq("rebuilt")].groupby(["group", "fraction"]).agg(alert_share=("alert_share", "mean"),
                                                                             low=("alert_share", "min"), high=("alert_share", "max")).reset_index()
    fig, ax = plt.subplots(figsize=(6.8, 3.8), layout="constrained")
    for name, part in c.groupby("group"):
        ax.fill_between(100 * part.fraction, 100 * part.low, 100 * part.high, color=colors[name], alpha=.12, lw=0)
        ax.plot(100 * part.fraction, 100 * part.alert_share, marker="o", lw=2, color=colors[name], label=name.replace("_", " ").capitalize())
    ax.set(xlabel="Distance moved toward a matched donor bank (%)", ylabel="Alerts still active (%)", ylim=(0, 104),
           title="Response of alerts to one group of financial ratios")
    ax.grid(axis="y", color=grid, lw=.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.supxlabel("Mean of three seeds; shading spans the seeds.", fontsize=8, color=ink)
    fig.savefig(directory / "response_curves.png", dpi=180, metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
