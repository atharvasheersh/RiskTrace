"""Task 2: independent logistic-regression and XGBoost replication on the frozen folds.

    python -m risktrace_ayush.replicate --smoke   # annual_2012, seed 11 only
    python -m risktrace_ayush.replicate           # nine folds, prescribed seeds

Settings come from selected_models.json; nothing is tuned here. The runner uses its own data
rebuild, membership selection and scaling, and the native XGBoost API instead of the original
scikit-learn wrapper. A Newton solver separately finds the exact logistic optimum, which
bounds how much of any difference is solver tolerance.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

from .common import (FOLDS, ROOT, SEEDS, development, member, provenance, read_json, sha, standardize,
                     write_csv, write_json)

OUTPUT = ROOT / "results/ayush_replication"
REFERENCE = ROOT / "results/predictive"
TOLERANCE = 1e-6  # maximum absolute probability difference accepted as a replication


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def fit_logistic(x, y, c):
    model = LogisticRegression(C=c, max_iter=2000, solver="lbfgs").fit(x, y)
    return np.append(model.coef_.ravel(), model.intercept_[0])


def objective_value(w, x, y, c):
    margin = x @ w[:-1] + w[-1]
    return float(c * np.sum(np.logaddexp(0, margin) - y * margin) + .5 * np.sum(w[:-1] ** 2))


def newton_logistic(x, y, c, tolerance=1e-12):
    """Exact optimum of the same objective: C * log loss + ||w||^2 / 2, intercept unpenalized."""
    design = np.column_stack([x, np.ones(len(x))])
    penalty = np.append(np.ones(x.shape[1]), 0.0)

    def objective(w):
        margin = design @ w
        return c * np.sum(np.logaddexp(0, margin) - y * margin) + .5 * np.sum(penalty * w * w)

    w = np.append(np.zeros(x.shape[1]), np.log(y.mean() / (1 - y.mean())))
    for _ in range(200):
        p = sigmoid(design @ w)
        gradient = c * design.T @ (p - y) + penalty * w
        if np.abs(gradient).max() < tolerance * max(1, c * len(y)):
            return w
        hessian = c * (design * (p * (1 - p))[:, None]).T @ design + np.diag(penalty)
        step, scale = np.linalg.solve(hessian, gradient), 1.0
        while objective(w - scale * step) > objective(w) + 1e-12 * abs(objective(w)) and scale > 1e-8:
            scale /= 2
        w = w - scale * step
    raise RuntimeError("Newton iterations did not converge")


def fit_xgboost(x, y, candidate, seed):
    parameters = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist", nthread=2,
                      max_depth=candidate["max_depth"], learning_rate=candidate["learning_rate"], subsample=.8,
                      colsample_bytree=1., min_child_weight=3, reg_lambda=1., scale_pos_weight=1.,
                      base_score=float(y.mean()), seed=seed)
    return xgb.train(parameters, xgb.QuantileDMatrix(x, label=y, nthread=2), num_boost_round=candidate["n_estimators"])


def label_observability(train, origin):
    """Every training outcome must be known strictly before the forecast origin."""
    origin = pd.Timestamp(origin)
    late_report = train.availability_date >= origin
    open_window = train.horizon_end_12m >= origin
    late_failure = train.label_12m.eq(1) & (train.failure_date >= origin)
    return dict(origin=str(origin.date()), train_rows=len(train), train_positive_quarters=int(train.label_12m.sum()),
                train_failed_banks=int(train.loc[train.label_12m.eq(1), "CERT"].nunique()),
                reports_unavailable_at_origin=int(late_report.sum()), outcome_windows_open_at_origin=int(open_window.sum()),
                failures_after_origin=int(late_failure.sum()),
                latest_outcome_window_end=str(train.horizon_end_12m.max().date()),
                minimum_slack_days=int((origin - train.horizon_end_12m.max()).days))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true")
    smoke = parser.parse_args().smoke
    panel, keys, prep, dataset = development()
    selected = read_json(REFERENCE / "selected_models.json")
    output = OUTPUT / "smoke_annual_2012" if smoke else OUTPUT
    observability, predictions, configurations, solver, converged = [], [], [], [], []
    for fold in FOLDS[:1] if smoke else FOLDS:
        train, valid = member(panel, keys, fold, "train"), member(panel, keys, fold, "validation")
        checks = label_observability(train, prep[fold]["fit_origin"])
        if checks["reports_unavailable_at_origin"] or checks["outcome_windows_open_at_origin"] or checks["failures_after_origin"]:
            raise ValueError(f"{fold}: a training label was not observable at the origin")
        if set(train.row_id) & set(valid.row_id):
            raise ValueError("Training and validation overlap")
        observability.append(dict(fold=fold, **checks))
        x, y, z = standardize(train, prep[fold]), train.label_12m.to_numpy(float), standardize(valid, prep[fold])
        for family in ["logistic", "xgboost"]:
            candidate = selected[family]["candidate"]
            for seed in SEEDS[family][:1] if smoke else SEEDS[family]:
                if family == "logistic":
                    w, exact = fit_logistic(x, y, candidate["C"]), newton_logistic(x, y, candidate["C"])
                    p = sigmoid(z @ w[:-1] + w[-1])
                    q = sigmoid(z @ exact[:-1] + exact[-1])
                    tight = LogisticRegression(C=candidate["C"], max_iter=10000, tol=1e-10, solver="newton-cholesky").fit(x, y)
                    third = np.append(tight.coef_.ravel(), tight.intercept_[0])
                    solver.append(dict(fold=fold, max_probability_difference=float(np.abs(p - q).max()),
                                       max_coefficient_difference=float(np.abs(w - exact).max()),
                                       objective_reference=objective_value(w, x, y, candidate["C"]),
                                       objective_exact=objective_value(exact, x, y, candidate["C"]),
                                       second_solver_vs_exact=float(np.abs(third - exact).max())))
                    converged.append(valid[["row_id", "CERT", "report_date", "availability_date", "failure_date"]].assign(
                        y=valid.label_12m.astype(int), reference=p, exact=q))
                    path = output / f"models/logistic/{fold}.json"
                    write_json(path, dict(coefficients=w[:-1].tolist(), intercept=float(w[-1])))
                else:
                    model = fit_xgboost(x, y, candidate, seed)
                    p = model.predict(xgb.DMatrix(z)).astype(float)
                    path = output / f"models/xgboost/{fold}_seed{seed}.ubj"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    model.save_model(path)
                predictions.append(valid[["row_id", "CERT", "report_date", "availability_date", "failure_date"]].assign(
                    y=valid.label_12m.astype(int), probability=p, family=family, fold=fold, seed=seed))
                configurations.append(dict(family=family, fold=fold, seed=seed, candidate=candidate,
                                           train_rows=len(train), validation_rows=len(valid), origin=prep[fold]["fit_origin"],
                                           training_keys_sha256=prep[fold]["training_keys_sha256"],
                                           model_path=path.relative_to(ROOT).as_posix(), model_sha256=sha(path.read_bytes())))
    everything = pd.concat(predictions, ignore_index=True)
    comparison = compare(everything, configurations, smoke)
    write_csv(pd.DataFrame(observability), output / "label_observability.csv")
    write_csv(pd.DataFrame(solver), output / "logistic_solver_check.csv")
    write_csv(comparison, output / "comparison_by_fold.csv")
    if not smoke:
        write_csv(solver_sensitivity(pd.concat(converged, ignore_index=True)), output / "logistic_solver_sensitivity.csv")
    write_json(output / "run_configurations.json", configurations)
    for family in ["logistic", "xgboost"]:
        part = everything.loc[everything.family.eq(family)].drop(columns="family")
        write_csv(part, output / f"{family}_predictions.csv.gz")
    passed = bool(comparison.within_tolerance.all())
    provenance(output, "python -m risktrace_ayush.replicate" + (" --smoke" if smoke else ""),
               dict(tolerance=TOLERANCE, seeds=SEEDS, selected={f: selected[f]["candidate"] for f in SEEDS}),
               ["Frozen training keys, transforms and split digests reproduced", "All training labels observable at every origin",
                f"All predictions within {TOLERANCE} of the reference: {passed}"],
               ["The reference logistic solver stops before its optimum; see logistic_solver_check.csv"], dataset)
    print(comparison.to_string(index=False))
    if not passed:
        raise SystemExit("Replication exceeds the stated tolerance")


def solver_sensitivity(f):
    """Would the logistic results change if the solver had been run to convergence?"""
    from .evaluate import MAIN, average_precision, brier, operating_point, threshold_for
    rows = []
    for name in ["reference", "exact"]:
        p = f[name].to_numpy()
        tau = threshold_for(p[f.y.eq(0)], MAIN)
        point = operating_point(f.assign(probability=p), p > tau)
        rows.append(dict(solution=name, average_precision=average_precision(f.y, p), brier=brier(f.y, p), threshold=tau,
                         **{k: point[k] for k in ["alerted_positive_quarters", "positive_quarters", "detected_banks", "failed_banks"]}))
    return pd.DataFrame(rows)


def compare(everything, configurations, smoke):
    """Seed-mean predictions against the saved reference, fold by fold.

    Seed-level reference predictions were never committed, so a single-seed XGBoost smoke run
    is compared through the original fitting function instead of the saved three-seed mean.
    """
    rows = []
    for (family, fold), part in everything.groupby(["family", "fold"], sort=False):
        mean = part.groupby("row_id").agg(probability=("probability", "mean"), y=("y", "first"))
        saved = pd.read_csv(REFERENCE / f"{family}_validation.csv.gz").set_index("row_id")
        saved = saved.loc[saved.report_date.str[:4].eq(fold[-4:])]
        if set(saved.index) != set(mean.index):
            raise ValueError("Validation keys differ from the reference")
        saved = saved.loc[mean.index]
        if not (saved.y == mean.y).all():
            raise ValueError("Validation labels differ from the reference")
        basis = "saved reference predictions"
        target = saved.probability.to_numpy()
        if smoke and family == "xgboost":
            basis, target = "original fitting function, same seed", original_seed_prediction(fold, mean.index)
        difference = np.abs(mean.probability.to_numpy() - target)
        # The original averaged float32 seed outputs in float32; repeat that to isolate rounding.
        wide = part.pivot(index="row_id", columns="seed", values="probability").loc[mean.index].to_numpy()
        single = np.mean([wide[:, i].astype(np.float32) for i in range(wide.shape[1])], axis=0)
        in_single = np.abs(single - target.astype(np.float32)).max() if family == "xgboost" else difference.max()
        rows.append(dict(family=family, fold=fold, seeds=part.seed.nunique(), rows=len(mean), positive_quarters=int(mean.y.sum()),
                         basis=basis, max_abs_difference=float(difference.max()), mean_abs_difference=float(difference.mean()),
                         rows_above_1e_9=int((difference > 1e-9).sum()), max_difference_same_precision=float(in_single),
                         explanation=("CSV rounding of the saved value" if family == "logistic" else "none" if smoke else
                                      "reference averaged seeds in float32; this runner uses float64"), within_tolerance=bool(difference.max() <= TOLERANCE)))
    return pd.DataFrame(rows)


def original_seed_prediction(fold, index, seed=11):
    import tempfile
    from pathlib import Path

    from risktrace.predictive import fit_tabular, predict_tabular
    panel, keys, prep, _ = development()
    train, valid = member(panel, keys, fold, "train"), member(panel, keys, fold, "validation")
    candidate = read_json(REFERENCE / "selected_models.json")["xgboost"]["candidate"]
    with tempfile.TemporaryDirectory() as directory:
        model = fit_tabular("xgboost", candidate, seed, train, prep[fold], Path(directory))
    return pd.Series(predict_tabular(model, valid, prep[fold]).astype(float), index=valid.row_id).loc[index].to_numpy()


if __name__ == "__main__":
    main()
