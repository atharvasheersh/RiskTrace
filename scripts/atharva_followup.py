"""Development-only follow-up, with separate artifacts for each numbered step."""
import argparse
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

from risktrace.analysis import load_analysis, preprocess_fit, source_records, compare_raw_fields
from risktrace.core import ROOT, config, normalize, write_json
from risktrace.holdout import load_checkpoint, require_frozen_plan
from risktrace.metrics import alarm_threshold, calibration_table, prediction_metrics
from risktrace.predictive import probability_frame, role_frame, settings
from risktrace.protocol import training_mask
from risktrace.temporal import deterministic, predict_neural, sequence, train_neural

OUTPUT = ROOT / "results/atharva_followup"
REFERENCE = ROOT / "results/predictive"
FOLDS = [f"annual_{year}" for year in range(2012, 2021)]
GRAPHS = ["gat", "gat_gru", "gat_gru_random", "gat_gru_exogenous"]
MODELS = ["logistic", "xgboost", "gru", *GRAPHS]
TOLERANCE = 1e-6


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def read_predictions(path):
    return pd.read_csv(path, dtype={"CERT": str}).set_index("row_id").sort_index()


def save(frame, name, compressed=False):
    path = OUTPUT / name
    body = frame.to_csv(index=False, lineterminator="\n").encode()
    if compressed:
        import gzip
        body = gzip.compress(body, mtime=0)
    path.write_bytes(body)


def compare(actual, reference):
    fields = ["CERT", "y", "report_date", "availability_date", "failure_date"]
    assert actual.index.is_unique and reference.index.is_unique
    assert actual.index.equals(reference.index)
    for field in fields:
        left = actual[field].astype(str).replace("NaT", "nan")
        right = reference[field].astype(str).replace("NaT", "nan")
        assert left.equals(right), field
    error = float(np.max(np.abs(actual.probability - reference.probability)))
    assert error <= TOLERANCE, error
    return error


def verify_data(panel, roles, prep, meta):
    reference = json.loads(subprocess.check_output(
        ["git", "show", "51e3652:data/manifests/analysis_v1.json"], cwd=ROOT))
    assert all(meta[k] == reference[k] for k in ("sha256", "split_keys_sha256", "preprocessing_sha256"))
    assert not panel.duplicated(["CERT", "report_date"]).any()
    spec = config()
    split_spec = yaml.safe_load((ROOT / "configs/splits.yaml").read_text())
    raw, _, lineage, cutoff = source_records()
    source = normalize(raw, spec)
    assert len(source) == len(panel)
    assert set(zip(source.CERT, source.REPDTE.astype(str))) == set(lineage)
    assert all(lineage[(c, str(d))] == digest for c, d, digest in
               zip(panel.CERT, panel.REPDTE, panel.source_sha256))
    assert cutoff == meta["outcome_cutoff"]
    conflicts = compare_raw_fields(panel, source, spec["api"]["financial_fields"])
    assert conflicts.empty
    assert not roles.duplicated(["fold", "role", "row_id"]).any()
    rows = []
    good = panel.usable_financials & ~panel.already_failed & panel.label_12m.notna()
    for fold in [*FOLDS, "final"]:
        origin = (pd.Timestamp(split_spec["final_fit_origin"]) if fold == "final" else
                  pd.Timestamp(f"{fold[-4:]}-03-31") + pd.Timedelta(days=spec["availability_lag_days"]))
        train = role_frame(panel, roles, fold, "train")
        expected = panel.loc[training_mask(panel, origin)]
        assert train.row_id.tolist() == expected.row_id.tolist()
        assert train.horizon_end_12m.lt(origin).all()
        actual = preprocess_fit(train, split_spec["feature_list"], origin, meta["sha256"])
        for key, value in actual.items():
            if key in {"median", "mean", "scale"}:
                np.testing.assert_allclose(value, prep[fold][key], rtol=1e-12, atol=1e-14)
            else:
                assert value == prep[fold][key], (fold, key)
        role = "test" if fold == "final" else "validation"
        evaluation = role_frame(panel, roles, fold, role)
        expected_eval = (good & panel.label_mature_by_snapshot &
                         panel.report_date.between(split_spec["test_report_start"], split_spec["test_report_end"])
                         if fold == "final" else good & panel.report_date.dt.year.eq(int(fold[-4:])))
        assert evaluation.row_id.tolist() == panel.loc[expected_eval, "row_id"].tolist()
        assert not set(train.row_id) & set(evaluation.row_id)
        rows.append({"fold": fold, "origin": origin.date(), "training_rows": len(train),
                     "latest_training_horizon_end": train.horizon_end_12m.max().date(),
                     "evaluation_rows": len(evaluation), "preprocessing_verified": True})
    save(pd.DataFrame(rows), "07_fold_checks.csv")
    save(pd.DataFrame(columns=["CERT", "report_date", "field", "source", "original_value",
                               "proposed_value", "resolution"]), "07_discrepancy_ledger.csv")
    write_json(OUTPUT / "07_integration.json", {
        "dataset_id": meta["dataset_id"], "raw_source_rows_checked": len(source),
        "source_conflicts": len(conflicts), "frozen_role_memberships_checked": len(roles),
        "accepted_corrections": 0, "ayush_ledger_received": False,
        "ledger_note": "No proposals received. The empty ledger does not represent completed collaborator review."
    })


def selected():
    return read_json(REFERENCE / "selected_models.json")


def cached_model(family, fold, seed):
    candidate = selected()[family]["candidate"]
    records = read_json(REFERENCE / f"{family}_run_manifest.json")
    record = next(rec for rec in records if rec["fold"] == fold and rec["seed"] == seed
                  and rec["candidate"] == candidate)
    deterministic(seed)
    return load_checkpoint(record), record


def reproduce_gru(panel, roles, prep, meta):
    selection = selected()["gru"]
    ref = pd.read_csv(ROOT / "results/cache/gru_validation_seeds.csv.gz", dtype={"CERT": str})
    fits, predictions, comparisons = [], [], []
    for fold in FOLDS:
        fit = role_frame(panel, roles, fold, "train")
        evaluation = role_frame(panel, roles, fold, "validation")
        for seed in selection["seeds"]:
            start = time.perf_counter()
            model, _ = train_neural("gru", selection["candidate"], seed, fit, panel, prep[fold], settings())
            probabilities = predict_neural(model, panel, evaluation, prep[fold])
            actual = probability_frame(evaluation, probabilities)
            expected = ref.loc[ref.seed.eq(seed) & ref.row_id.isin(actual.row_id)]
            error = compare(actual.set_index("row_id").sort_index(), expected.set_index("row_id").sort_index())
            fits.append(dict(fold=fold, seed=seed, rows=len(actual), max_abs_error=error,
                             seconds=time.perf_counter()-start))
            predictions.append(actual.assign(fold=fold, seed=seed))
            print(f"Verified GRU {fold}, seed {seed}, error {error:.3g}", flush=True)
        for family in ["gru", "logistic", "xgboost"]:
            saved = read_predictions(REFERENCE / f"{family}_validation.csv.gz")
            expected = saved.loc[saved.report_date.str.startswith(fold[-4:])]
            actual = probability_frame(evaluation, np.zeros(len(evaluation))).set_index("row_id").sort_index()
            actual["probability"] = expected.probability
            compare(actual, expected)
            seq = sequence(panel, prep[fold], evaluation.report_date.max())
            positions = [seq["mapping"][key] for key in evaluation.row_id]
            assert all(seq["active"][q,i] for q,i in positions)
            comparisons.append(dict(fold=fold, family=family, rows=len(expected),
                positive_quarters=int(expected.y.sum()), distinct_failures=expected.loc[expected.y.eq(1),"CERT"].nunique(),
                gru_input_resets=sum(int(seq["reset"][q,i]) for q,i in positions),
                source="repository reference, no Ayush replication received"))
    save(pd.DataFrame(fits), "08_gru_fits.csv")
    save(pd.concat(predictions, ignore_index=True), "08_gru_predictions.csv.gz", compressed=True)
    save(pd.DataFrame(comparisons), "08_fold_comparability.csv")
    write_json(OUTPUT / "08_provenance.json", {"dataset_id": meta["dataset_id"],
        "candidate": selection["candidate"], "seeds": selection["seeds"], "python": sys.version,
        "torch": torch.__version__, "comparison_tolerance": TOLERANCE,
        "first_fold_gate": "Every seed in annual_2012 matched before fitting later folds"})


def verify_graphs(panel, roles, prep, meta):
    from risktrace.graph_models import prepare_graph, snapshot_neighbors

    checks, metrics, calibration = [], [], []
    plan = require_frozen_plan()
    for family in GRAPHS:
        reference = pd.read_csv(ROOT / f"results/cache/{family}_validation_seeds.csv.gz", dtype={"CERT": str})
        selection = selected()[family]
        for fold in FOLDS:
            evaluation = role_frame(panel, roles, fold, "validation")
            end = evaluation.report_date.max()
            for seed in selection["seeds"]:
                model, record = cached_model(family, fold, seed)
                actual = probability_frame(evaluation, predict_neural(model, panel, evaluation, prep[fold]))
                expected = reference.loc[reference.seed.eq(seed) & reference.row_id.isin(actual.row_id)]
                error = compare(actual.set_index("row_id").sort_index(), expected.set_index("row_id").sort_index())
                assert model.evaluation_graph_sha256 == record["evaluation_graph_sha256"]
                if seed == selection["seeds"][0]:
                    seq = prepare_graph(sequence(panel, prep[fold], end), model.kind, model.k, seed)
                    neighbors, valid, active = (seq[k].numpy() for k in ("neighbors", "edge_valid", "active"))
                    bank_pos = np.arange(len(seq["ids"]))
                    assert (neighbors[:, :, 0] == bank_pos).all() and valid[:, :, 0].all()
                    for q, date in enumerate(seq["dates"]):
                        n, v = snapshot_neighbors(seq["x"][q].numpy(), active[q], model.kind,
                                                  model.k, seq["states"][q], seq["ids"], seed+q)
                        np.testing.assert_array_equal(n, neighbors[q])
                        np.testing.assert_array_equal(v, valid[q])
                        targets, slots = np.where(v[:, 1:])
                        assert active[q, targets].all() and active[q, n[targets, slots+1]].all()
                        assert (n[targets, slots+1] != targets).all()
                        assert date <= end
                checks.append(dict(family=family, fold=fold, seed=seed, rows=len(actual),
                                   max_abs_error=error, graph_sha256=model.evaluation_graph_sha256))
        print(f"Verified {family} on {len(FOLDS)} folds", flush=True)
    for family in MODELS:
        frame = read_predictions(REFERENCE / f"{family}_validation.csv.gz")
        expected = read_predictions(REFERENCE / "gru_validation.csv.gz")
        compare(frame.assign(probability=expected.probability), expected)
        threshold = selected()[family]["threshold"]
        assert np.isclose(threshold, alarm_threshold(frame.y, frame.probability))
        values, _ = prediction_metrics(frame, threshold)
        metrics.append(dict(family=family, **values))
        calibration.append(calibration_table(frame).reset_index().assign(family=family))
    save(pd.DataFrame(checks), "09_checkpoint_checks.csv")
    save(pd.DataFrame(metrics), "09_matched_comparisons.csv")
    save(pd.concat(calibration), "09_calibration.csv")
    write_json(OUTPUT / "09_provenance.json", {"dataset_id": meta["dataset_id"],
        "source_hashes": plan["source_hashes"], "new_architecture_or_hyperparameter_ablations": 0,
        "comparisons": "Previously selected configurations and existing structural controls"})


def full_replay_check(model, seq, states, panel, forecast, row, lag, donor, prep):
    from risktrace.audit import RAW, feature_array, replace_groups
    from risktrace.explanation_eval import SUBSETS, edited_probabilities
    from risktrace.graph_models import snapshot_neighbors

    q, bank = seq["mapping"][row]
    edit = q - lag
    original = panel.loc[(seq["dates"][edit], seq["ids"][bank])]
    donor_row = panel.loc[(seq["dates"][edit], donor)]
    changed = replace_groups(original[RAW].to_numpy(float), donor_row[RAW].to_numpy(float), SUBSETS[0])
    value = ((feature_array(changed[None])[0] - prep["mean"]) / prep["scale"]).astype(np.float32)
    full = dict(seq)
    full["x"] = seq["x"].clone()
    full["x"][edit, bank] = torch.tensor(value)
    errors = []
    assert seq["dates"][q] == forecast
    for rebuild in [False, True]:
        if rebuild:
            full["neighbors"], full["edge_valid"] = seq["neighbors"].clone(), seq["edge_valid"].clone()
            n, v = snapshot_neighbors(full["x"][edit].numpy(), seq["active"][edit].numpy(),
                                      model.kind, model.k, seq["states"][edit], seq["ids"], model.seed+edit)
            full["neighbors"][edit], full["edge_valid"][edit] = torch.tensor(n), torch.tensor(v)
        local, _ = edited_probabilities(model, seq, states, q, edit, [bank], value[None], rebuild)
        with torch.no_grad():
            probability = torch.sigmoid(model(full)[q, bank] - np.log(model.positive_weight)).item()
        error = abs(float(local[0]) - probability)
        assert error <= TOLERANCE
        errors.append(error)
    return max(errors)


def audit_development(panel, roles, prep, meta):
    from risktrace.explanation_eval import SUBSETS, financial_audit, parameter_hash
    from risktrace.graph_models import prepare_graph

    plan = require_frozen_plan()
    spec = dict(plan["settings"]["explanations"], sensitivity_rows_per_quarter=8)
    cases, invalid, coverage, replays = [], [], [], []
    indexed = panel.set_index(["report_date", "CERT"])
    for fold in FOLDS:
        train = role_frame(panel, roles, fold, "train")
        evaluation = role_frame(panel, roles, fold, "validation")
        for family, seeds in [("gat_gru", [11, 29, 47]), ("gat_gru_exogenous", [11])]:
            for seed in seeds:
                model, _ = cached_model(family, fold, seed)
                seq = prepare_graph(sequence(panel, prep[fold], evaluation.report_date.max()),
                                    model.kind, model.k, seed)
                original_hash = parameter_hash(model)
                with torch.no_grad():
                    _, states = model(seq, return_states=True)
                threshold = plan["seed_alert_thresholds"][family][str(seed)]
                good, bad = financial_audit(model, seq, states, panel, evaluation, prep[fold], spec, seed,
                    {"train_keys": train.row_id, "threshold": threshold, "sample": True})
                assert original_hash == parameter_hash(model)
                if model.kind == "exogenous":
                    assert good.max_gap.eq(0).all()
                for lag in spec["edit_lags_quarters"]:
                    g = good.loc[good.lag.eq(lag)]
                    excluded = bad.loc[bad.lag.eq(lag)]
                    invalid_subsets = excluded["subset"].ne("not_attempted").sum()
                    unattempted = excluded["subset"].eq("not_attempted").sum()
                    sampled = sum(min(len(x), spec["sensitivity_rows_per_quarter"])
                                  for _, x in evaluation.groupby("report_date"))
                    assert g.valid_subsets.sum() + invalid_subsets == len(SUBSETS) * (sampled-unattempted)
                    complete = g.loc[g.complete_group_audit]
                    coverage.append(dict(fold=fold, family=family, seed=seed, lag=lag,
                        sampled_rows=sampled, no_valid_subsets=sampled-unattempted-len(g),
                        skipped_rows=unattempted, invalid_subsets=invalid_subsets,
                        valid_cases=len(g), complete_cases=len(complete),
                        top_rank_differences=int(complete.top1_disagrees.sum()) if len(complete) else 0,
                        alert_differences=int(g.any_paired_alert_disagreement.sum()),
                        mean_probability_gap=g.mean_gap.mean(), threshold=threshold))
                    if seed == 11 and not complete.empty:
                        example = complete.sort_values("row_id").iloc[0]
                        error = full_replay_check(model, seq, states, indexed,
                            pd.Timestamp(example.report_date), example.row_id, lag, example.donor, prep[fold])
                        replays.append(dict(fold=fold, family=family, seed=seed, lag=lag,
                                           row_id=example.row_id, max_abs_error=error))
                cases.append(good.assign(fold=fold, family=family))
                if not bad.empty:
                    invalid.append(bad.assign(fold=fold, family=family))
    save(pd.concat(cases), "10_financial_cases.csv.gz", compressed=True)
    save(pd.concat(invalid), "10_invalid_attempts.csv.gz", compressed=True)
    save(pd.DataFrame(coverage), "10_denominators.csv")
    save(pd.DataFrame(replays), "10_full_replay_checks.csv")
    write_json(OUTPUT / "10_provenance.json", {"dataset_id": meta["dataset_id"], "sample": spec,
        "threshold_use": "Retrospective diagnostic using previously locked pooled development thresholds",
        "prototype_received": False})


def robustness(panel, roles, prep, meta):
    from risktrace.robustness import crossed_draws, institution_components, weighted_metric

    plan = require_frozen_plan()
    reference = read_predictions(REFERENCE / "xgboost_validation.csv.gz")
    eligible_history = panel.loc[panel.report_date.le("2020-12-31")]
    components = institution_components(eligible_history)
    n = plan["settings"]["robustness"]["paired_bootstrap_replicates"]
    weights = list(crossed_draws(reference, components, n, plan["settings"]["robustness"]["seed"]))
    y = reference.y.to_numpy()
    seeds, periods, differences = [], [], []
    for family in MODELS:
        frame = read_predictions(REFERENCE / f"{family}_validation.csv.gz")
        compare(frame.assign(probability=reference.probability), reference)
        threshold = selected()[family]["threshold"]
        for year, group in frame.groupby(frame.report_date.str[:4]):
            values, _ = prediction_metrics(group, threshold)
            periods.append(dict(family=family, year=year, **values))
        seed_path = ROOT / f"results/cache/{family}_validation_seeds.csv.gz"
        source = pd.read_csv(seed_path, dtype={"CERT": str})
        for seed, group in source.groupby("seed"):
            group = group.set_index("row_id").sort_index()
            compare(group.assign(probability=reference.probability), reference)
            values, _ = prediction_metrics(group, threshold)
            seeds.append(dict(family=family, seed=int(seed), **values))
        for metric in ["average_precision", "brier"]:
            base = reference.probability.to_numpy()
            actual = frame.probability.to_numpy()
            deltas = np.array([weighted_metric(y, actual, w, metric) -
                               weighted_metric(y, base, w, metric) for w in weights])
            defined = deltas[np.isfinite(deltas)]
            lower, upper = np.quantile(defined, [.025, .975])
            differences.append(dict(family=family, reference="xgboost", metric=metric,
                point=weighted_metric(y, actual, np.ones(len(y)), metric) -
                      weighted_metric(y, base, np.ones(len(y)), metric),
                lower=lower, upper=upper, defined=len(defined), undefined=n-len(defined),
                positive_quarters=int(y.sum()), distinct_failures=reference.loc[reference.y.eq(1),"CERT"].nunique()))
    save(pd.DataFrame(seeds), "11_seed_metrics.csv")
    save(pd.DataFrame(periods), "11_report_year_metrics.csv")
    save(pd.DataFrame(differences), "11_paired_uncertainty.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int, choices=range(7,12))
    step = parser.parse_args().step
    OUTPUT.mkdir(parents=True, exist_ok=True)
    require_frozen_plan()
    panel, roles, prep, meta = load_analysis()
    {7: verify_data, 8: reproduce_gru, 9: verify_graphs, 10: audit_development,
     11: robustness}[step](panel, roles, prep, meta)


if __name__ == "__main__":
    main()
