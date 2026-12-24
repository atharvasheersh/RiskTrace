"""Unit checks for Ayush's workstream. None of them needs the downloaded data."""
import json

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from risktrace.core import label_panel, normalize
from risktrace.metrics import alarm_threshold, prediction_metrics
from risktrace_ayush.check_data import key_checks, value_checks
from risktrace_ayush.common import derive, drop_newest_failures, frozen_bytes, hash_sample, label, sha, spec
from risktrace_ayush.evaluate import average_precision, chronological, events, fit_recalibration, operating_point, threshold_for
from risktrace_ayush.explain import exhaustive_shap
from risktrace_ayush.replicate import label_observability, newton_logistic


def record(cert=1, date="20200331", **changes):
    base = dict(CERT=cert, REPDTE=date, NAME="A BANK", RSSDID=10 + cert, STALP="NY", BKCLASS="NM", INSAGNT1="DIF", ASSET=2_000_000,
                LIAB=1_800_000, EQ=200_000, EQTOT=200_000, DEP=1_500_000, DEPDOM=1_500_000, DEPUNINS=500_000, DEPINS=1_000_000,
                CHBAL=200_000, LNLSNET=1_180_000, LNLSGR=1_200_000, NCLNLS=12_000, SC=400_000, SCAF=300_000, NETINC=5_000)
    return base | changes


def rules(records):
    rows = []
    value_checks(derive(pd.DataFrame(records), spec()), spec(), rows)
    return {(r["rule"], r["CERT"], r["REPDTE"]) for r in rows}


def test_clean_record_has_no_issue():
    assert rules([record()]) == set()


@pytest.mark.parametrize("change,rule", [
    (dict(LIAB=1_700_000), "accounting_identity"), (dict(NCLNLS=1_300_000), "ratio_impossible"),
    (dict(SC=900_000), "ratio_impossible"), (dict(CHBAL=-1), "negative_balance"), (dict(DEPUNINS=np.nan), "missing_value"),
    (dict(LIAB=2_010_000, EQTOT=-10_000, EQ=-10_000), "negative_equity"), (dict(DEPUNINS=1_600_000), "deposit_scope"),
    (dict(EQ=150_000), "equity_definition")])
def test_each_fault_is_reported_against_its_bank_and_quarter(change, rule):
    assert (rule, "7", "20200331") in rules([record(), record(7, **change)])


def test_unit_error_and_copied_quarter_are_flagged():
    money = ["ASSET", "LIAB", "EQ", "EQTOT", "DEP", "DEPDOM", "DEPUNINS", "DEPINS", "CHBAL", "LNLSNET", "LNLSGR", "NCLNLS", "SC", "SCAF"]
    scaled = {k: record()[k] * 1000 for k in money}
    found = rules([record(), record(date="20200630", **scaled), record(2), record(2, "20200630")])
    assert ("scale_jump", "1", "20200630") in found and ("repeated_values", "2", "20200630") in found


def test_key_checks_find_duplicates_strangers_and_gaps():
    rows = []
    raw = pd.DataFrame([record(), record(), record(5), record(2, "20200215")])
    key_checks(raw, {("1", "20200331"), ("2", "20200331")}, {"1", "2"}, rows)
    assert {r["rule"] for r in rows} == {"duplicate_key", "outside_allocation", "invalid_report_date", "unexpected_key", "missing_key"}


def test_independent_derivation_matches_the_original_contract():
    records = [record(c, d, ASSET=2_000_000 + 7 * c, LIAB=1_800_000 + 7 * c) for c in (1, 2, 3) for d in ("20200331", "20200630", "20201231")]
    failures = [dict(CERT=2, FAILDATE="10/15/2020", RESTYPE1="PA"), dict(CERT=3, FAILDATE="9/1/2020", RESTYPE1="A/A")]
    contract = spec()
    ours = label(derive(pd.DataFrame(records), contract), failures, contract, pd.Timestamp(contract["as_of"]))
    theirs = label_panel(normalize(records, contract), failures, contract)
    assert ours.CERT.tolist() == theirs.CERT.tolist()
    np.testing.assert_allclose(ours.equity_ratio, theirs.equity_ratio)
    assert ours.usable_financials.tolist() == theirs.usable_financials.tolist()
    np.testing.assert_array_equal(ours.label_12m.fillna(-1), theirs.label_12m.fillna(-1).astype(float))


def test_restoring_index_metadata_and_dropping_later_failures_is_exact():
    def body(name, stamp, rows):
        return json.dumps(dict(meta=dict(total=len(rows), index=dict(name=name, createTimestamp=stamp)),
                               data=[dict(data=r, score=0) for r in rows], totals=dict(count=len(rows))), separators=(",", ":")).encode()
    old = body("failures_1", "2026-08-25T00:00:00Z", [dict(CERT=1), dict(CERT=2)])
    new = body("failures_2", "2026-12-07T00:00:00Z", [dict(CERT=1), dict(CERT=2), dict(CERT=3)])
    manifest = dict(source_index=dict(name="failures_1", createTimestamp="2026-08-25T00:00:00Z"), total=2)
    restored, removed = drop_newest_failures(manifest, frozen_bytes(manifest, new))
    assert sha(restored) == sha(old) and removed == [dict(CERT=3)]


def test_label_observability_counts_a_label_unknown_at_the_origin():
    f = pd.DataFrame(dict(CERT=["1", "2"], label_12m=[0., 1.], availability_date=pd.to_datetime(["2011-03-01", "2011-05-30"]),
                          failure_date=pd.to_datetime([None, "2012-06-15"])))
    f["horizon_end_12m"] = f.availability_date + pd.DateOffset(months=12)
    out = label_observability(f, "2012-05-30")
    assert out["outcome_windows_open_at_origin"] == 1 and out["failures_after_origin"] == 1


def test_newton_solution_is_the_optimum_of_the_sklearn_objective():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3000, 5))
    y = (rng.random(3000) < 1 / (1 + np.exp(4 - x[:, 0]))).astype(float)
    tight = LogisticRegression(C=1., tol=1e-10, max_iter=5000, solver="newton-cholesky").fit(x, y)
    np.testing.assert_allclose(newton_logistic(x, y, 1.), np.append(tight.coef_, tight.intercept_), atol=1e-6)


def test_metrics_match_independent_implementations_including_ties():
    rng = np.random.default_rng(2)
    y, p = (rng.random(4000) < .02).astype(int), rng.random(4000).round(2)
    assert average_precision(y, p) == pytest.approx(average_precision_score(y, p), abs=1e-12)
    assert np.isnan(average_precision(np.zeros(4), np.arange(4.)))
    for rate in [.005, .01, .05]:
        tau = threshold_for(p[y == 0], rate)
        assert (p[y == 0] > tau).mean() <= rate and tau == alarm_threshold(y, p, rate)


def warning_frame():
    f = pd.DataFrame(dict(CERT=["1", "1", "1", "2", "3"], y=[1, 1, 1, 1, 0], probability=[.9, .1, .8, .1, .9],
                          availability_date=pd.to_datetime(["2020-01-01", "2020-04-01", "2020-07-01", "2020-01-01", "2020-01-01"]),
                          failure_date=pd.to_datetime(["2020-12-31"] * 4 + [None])))
    return f.assign(row_id=list("abcde"), report_date=f.availability_date)


def test_repeated_quarters_count_once_as_an_event():
    f = warning_frame()
    alarm = f.probability > .5
    e = events(f, alarm).set_index("CERT")
    assert e.loc["1", ["first_alert_days", "sustained_alert_days"]].tolist() == [365, 183] and not e.loc["2", "detected"]
    point = operating_point(f, alarm)
    assert (point["positive_quarters"], point["failed_banks"], point["detected_banks"]) == (4, 2, 1)
    original, _ = prediction_metrics(f, .5)
    assert original["event_recall"] == point["event_recall"] and original["false_alarm_rate"] == point["achieved_false_alarm_rate"]


def test_chronological_rules_never_use_an_immature_outcome():
    dates = pd.date_range("2012-03-31", "2015-12-31", freq="QE")
    f = pd.DataFrame(dict(report_date=np.repeat(dates, 50)))
    f["availability_date"] = f.report_date + pd.Timedelta(days=60)
    f["horizon_end"] = f.availability_date + pd.DateOffset(months=12)
    f["fold"], f["CERT"] = "annual_" + f.report_date.dt.year.astype(str), "1"
    f["probability"] = np.random.default_rng(3).random(len(f)) / 10
    f["y"] = (np.arange(len(f)) % 97 == 0).astype(int)
    from risktrace_ayush import evaluate
    kept, evaluate.FOLDS = evaluate.FOLDS, [f"annual_{y}" for y in range(2012, 2016)]
    try:
        origins = {f"annual_{y}": f"{y}-05-30" for y in range(2012, 2016)}
        before, _, _ = chronological(f, origins)
        future = f.horizon_end >= pd.Timestamp("2014-05-30")
        after, _, _ = chronological(f.assign(y=np.where(future, 1 - f.y, f.y)), origins)
    finally:
        evaluate.FOLDS = kept
    assert before.threshold.isna().tolist() == [True, True, False, False]
    assert before.threshold[2] == after.threshold[2]


def test_recalibration_recovers_a_known_shift():
    rng = np.random.default_rng(4)
    s = rng.normal(-1, 1, 60000)
    y = (rng.random(60000) < 1 / (1 + np.exp(-(s - 1)))).astype(float)
    a, b = fit_recalibration(y, 1 / (1 + np.exp(-s)), True)
    assert a == pytest.approx(-1, abs=.06) and b == pytest.approx(1, abs=.06)


def test_exhaustive_shapley_matches_library_treeshap():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(800, 5)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] * x[:, 2] > 1).astype(float)
    model = xgb.train(dict(objective="binary:logistic", max_depth=2, tree_method="hist"), xgb.QuantileDMatrix(x, label=y), 15)
    library = model.predict(xgb.DMatrix(x[:3]), pred_contribs=True)
    for i in range(3):
        np.testing.assert_allclose(exhaustive_shap(model, x[i]), library[i, :5], atol=1e-4)


def test_hash_sample_ignores_outcomes_and_row_order():
    f = pd.DataFrame(dict(row_id=[f"{i}_q" for i in range(100)], report_date="q", y=0))
    chosen = set(hash_sample(f, 10).row_id)
    assert chosen == set(hash_sample(f.sample(frac=1, random_state=0).assign(y=1), 10).row_id) and len(chosen) == 10


def toy_graph():
    import torch
    from risktrace.graph_models import GraphTemporal
    from risktrace_ayush.alert_prototype import Local
    torch.manual_seed(0)
    model = GraphTemporal("gat_gru", 8, 3, 50., 0)
    for weight in model.parameters():
        weight.requires_grad_(False)
    seq = dict(x=torch.randn(1, 6, 5), neighbors=torch.tensor([[[i, *[(i + j) % 6 for j in (1, 2, 3)]] for i in range(6)]]),
               edge_valid=torch.ones(1, 6, 4, dtype=bool), reset=torch.ones(1, 6, dtype=bool), active=torch.ones(1, 6, dtype=bool), ids=list("abcdef"))
    logits, states = model(seq, return_states=True)
    return Local(model, seq, states, 0, list(range(6))), logits[0].numpy() - np.log(50.)


def test_alert_prototype_local_math_and_controls():
    from risktrace_ayush.alert_prototype import edge_rows, subset_values
    local, full = toy_graph()
    values = subset_values(local)
    np.testing.assert_allclose(values[(0, 1, 2)], full, atol=1e-5)
    meta = pd.DataFrame(dict(row_id=list("abcdef")))
    rows = edge_rows(local, .001, __import__("torch").ones(6), values[(0, 1, 2)], meta)
    one = rows.loc[rows.budget.eq(1)].pivot(index="row_id", columns="method", values="necessity")
    np.testing.assert_allclose(one.best_subset, one.single_deletion)
    assert (one.best_subset >= one.max(axis=1) - 1e-12).all()
    base = values[(0, 1, 2)]
    expected = base - np.mean([values[(1, 2)], values[(0, 2)], values[(0, 1)]], axis=0)
    np.testing.assert_allclose(one.random, expected)
