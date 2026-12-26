"""Task 1: validate the allocated banks and write one ledger row per bank-quarter issue.

    python -m risktrace_ayush.check_data                 # collection from the FDIC responses
    python -m risktrace_ayush.check_data --file my.csv   # any CSV with the shared raw schema

Exit status is 1 when a blocking issue is present, so the script can gate a handover.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from .common import (OWNER, RAW_NEW, ROOT, derive, provenance, read_json, sha, spec,
                     standardize, preprocessing, write_csv, write_json)

OUTPUT = ROOT / "results/ayush_data_checks"
COLLECTION = ROOT / "data/ayush/ayush_bank_panel.csv.gz"
TEXT = {"CERT", "REPDTE", "NAME", "RSSDID", "STALP", "BKCLASS", "INSAGNT1"}
LEDGER = ["CERT", "REPDTE", "name", "rule", "severity", "field", "observed", "expected", "source", "resolution"]
# severity: blocking = reject the record; exclude = keep it, not usable by a model;
# review = plausible but needs judgement; note = documented definition difference.
RULES = {
    "duplicate_key": ("blocking", "Reject. Never keep an arbitrary copy."),
    "invalid_report_date": ("blocking", "Reject. Reports are quarter-end."),
    "outside_allocation": ("blocking", "Remove. The bank belongs to the other owner."),
    "unexpected_key": ("blocking", "Remove or justify. Not an eligible record."),
    "missing_key": ("blocking", "Collect the absent bank-quarter."),
    "missing_value": ("exclude", "Leave null. Do not fill with zero."),
    "accounting_identity": ("exclude", "Keep and flag. ASSET must equal LIAB + EQTOT."),
    "negative_balance": ("exclude", "Keep and flag. Confirm against the filed Call Report."),
    "ratio_undefined": ("exclude", "Leave undefined. Zero-loan banks have no noncurrent ratio."),
    "ratio_impossible": ("exclude", "Keep and flag. The components exceed their total."),
    "negative_equity": ("review", "Keep. Negative book equity is plausible distress."),
    "deposit_scope": ("review", "Do not derive an uninsured ratio before checking scope."),
    "scale_jump": ("review", "Check for a merger before suspecting a unit error."),
    "repeated_values": ("review", "Check whether the previous quarter was copied forward."),
    "rssd_change": ("review", "Do not splice histories. Reset recurrent state."),
    "shared_rssd": ("review", "Do not join on RSSDID alone."),
    "source_revised": ("review", "Keep the frozen value. Adopt the revision only as a new dataset version."),
    "failure_after_freeze": ("review", "Do not relabel the freeze. Include in the next dataset version."),
    "equity_definition": ("note", "Use EQTOT for the identity and the equity ratio."),
}


def issue(rows, rule, frame, field, observed, expected, source=None):
    severity, resolution = RULES[rule]
    observed = observed if isinstance(observed, pd.Series) else pd.Series(observed, index=frame.index)
    expected = expected if isinstance(expected, pd.Series) else pd.Series(expected, index=frame.index)
    for i, r in frame.iterrows():
        rows.append(dict(CERT=r.CERT, REPDTE=str(r.REPDTE), name=r.get("NAME"), rule=rule, severity=severity,
                         field=field, observed=observed[i], expected=expected[i],
                         source=source or r.get("source_sha256"), resolution=resolution))


def key_checks(raw, expected_keys, allocated, rows):
    f = raw.copy()
    f["CERT"] = f.CERT.astype(int).astype(str)
    f["REPDTE"] = f.REPDTE.astype(str)
    duplicated = f.loc[f.duplicated(["CERT", "REPDTE"], keep=False)]
    issue(rows, "duplicate_key", duplicated, "CERT+REPDTE", "repeated key", "one record per bank-quarter")
    dates = pd.to_datetime(f.REPDTE, format="%Y%m%d", errors="coerce")
    issue(rows, "invalid_report_date", f.loc[~dates.dt.is_quarter_end.fillna(False).astype(bool)], "REPDTE",
          f.REPDTE, "quarter-end date")
    issue(rows, "outside_allocation", f.loc[~f.CERT.isin(allocated)], "CERT", f.CERT, f"allocated to {OWNER}")
    if expected_keys is not None:
        observed = set(zip(f.CERT, f.REPDTE))
        own = f.loc[f.CERT.isin(allocated)]
        extra = [k not in expected_keys for k in zip(own.CERT, own.REPDTE)]
        issue(rows, "unexpected_key", own.loc[extra], "CERT+REPDTE", "not in eligible source", "eligible record")
        missing = pd.DataFrame(sorted(expected_keys - observed), columns=["CERT", "REPDTE"])
        issue(rows, "missing_key", missing, "CERT+REPDTE", "absent", "eligible record")


def value_checks(f, contract, rows):
    """Checks on a derived frame that has unique keys."""
    numeric = [c for c in contract["api"]["financial_fields"] if c not in TEXT]
    for field in contract["api"]["financial_fields"]:
        issue(rows, "missing_value", f.loc[f[field].isna()], field, "null", "reported value")
    issue(rows, "accounting_identity", f.loc[~f.accounting_valid], "ASSET-LIAB-EQTOT", f.balance_residual,
          "within max(5, 1e-5*ASSET) thousand USD")
    for field in ["ASSET", "LIAB", "DEP", "DEPDOM", "DEPUNINS", "DEPINS", "CHBAL", "LNLSNET", "LNLSGR", "NCLNLS", "SC", "SCAF"]:
        issue(rows, "negative_balance", f.loc[f[field] < 0], field, f[field], ">= 0")
    issue(rows, "ratio_undefined", f.loc[f.LNLSGR.le(0)], "noncurrent_ratio", f.LNLSGR, "LNLSGR > 0")
    issue(rows, "negative_equity", f.loc[f.EQTOT < 0], "EQTOT", f.EQTOT, "normally > 0")
    slack = 1.00001
    parts = [("CHBAL+LNLSNET+SC <= ASSET", f.CHBAL + f.LNLSNET + f.SC, f.ASSET * slack),
             ("NCLNLS <= LNLSGR", f.NCLNLS, f.LNLSGR), ("LNLSNET <= LNLSGR", f.LNLSNET, f.LNLSGR),
             ("DEP <= LIAB", f.DEP, f.LIAB * slack)]
    for name, part, total in parts:
        issue(rows, "ratio_impossible", f.loc[part > total], name, part, "<= " + total.round(0).astype(str))
    for name, part, total in [("DEPDOM <= DEP", f.DEPDOM, f.DEP), ("DEPUNINS <= DEPDOM", f.DEPUNINS, f.DEPDOM),
                              ("SCAF <= SC", f.SCAF, f.SC)]:
        issue(rows, "deposit_scope" if "DEP" in name else "ratio_impossible", f.loc[part > total * slack], name, part,
              "<= " + total.round(0).astype(str))
    issue(rows, "equity_definition", f.loc[f.EQ.ne(f.EQTOT) & f.EQ.notna() & f.EQTOT.notna()], "EQ vs EQTOT", f.EQ, f.EQTOT)
    ordered = f.sort_values(["CERT", "report_date"])
    group = ordered.groupby("CERT")
    index = ordered.report_date.dt.year * 4 + ordered.report_date.dt.quarter
    consecutive = index.groupby(ordered.CERT).diff().eq(1)
    growth = ordered.ASSET / group.ASSET.shift()
    issue(rows, "scale_jump", ordered.loc[consecutive & ((growth > 1.5) | (growth < 1 / 1.5))], "ASSET quarter ratio",
          growth.round(4), "between 0.667 and 1.5")
    same = pd.concat([ordered[c].eq(group[c].shift()) for c in ["ASSET", "LIAB", "DEP", "LNLSGR", "SC"]], axis=1).all(axis=1)
    issue(rows, "repeated_values", ordered.loc[consecutive & same], "ASSET,LIAB,DEP,LNLSGR,SC", "unchanged", "quarterly movement")
    previous = group.RSSDID.shift()
    issue(rows, "rssd_change", ordered.loc[previous.notna() & ordered.RSSDID.ne(previous)], "RSSDID", ordered.RSSDID, previous)
    if not np.isfinite(f[numeric].fillna(0).to_numpy(float)).all():
        raise ValueError("Non-finite amounts")


def current_records(manifest):
    """The collected vintage, tagged with the file each row came from."""
    pieces = []
    for m in manifest:
        if m["group"] == "full" and m["endpoint"] == "financials":
            body = (RAW_NEW / m["frozen_path"].rsplit("/", 1)[1]).read_bytes()
            if sha(body) != m["sha256"]:
                raise ValueError("Collected response changed on disk")
            frame = pd.DataFrame([r["data"] for r in json.loads(body)["data"]]).drop(columns="ID")
            if len(frame) != m["total"]:
                raise ValueError("Row count differs from the source total")
            pieces.append(frame.assign(source_sha256=m["sha256"], matches_freeze=m["restored_matches_frozen"]))
    return pd.concat(pieces, ignore_index=True)


def revised_rows(everything):
    """Locate post-freeze revisions of the five model ratios by replaying saved predictions.

    The frozen 2022Q4-2025Q4 values are unavailable, but the saved logistic test forecasts are
    an exact function of them. A forecast that no longer reproduces marks a revised record.
    This reads saved outputs only; no test metric is computed.
    """
    model = read_json(ROOT / "artifacts/models/logistic/seed_11/model.json")
    prep = preprocessing()["final"]
    saved = pd.read_csv(ROOT / "results/final_evaluation/logistic_predictions.csv.gz").set_index("row_id").probability
    f = everything.loc[everything.row_id.isin(saved.index)]
    p = 1 / (1 + np.exp(-(standardize(f, prep) @ np.array(model["coefficients"]) + model["intercept"])))
    expected = saved.loc[f.row_id].to_numpy()
    changed = np.abs(p - expected) > 1e-12 + 1e-10 * expected
    return f.loc[changed].assign(replayed=p[changed], saved=expected[changed]), len(f), len(saved)


def owned_banks():
    allocation = pd.read_csv(ROOT / "data/bank_allocation.csv", dtype={"CERT": str})
    order = sorted(allocation.CERT, key=lambda c: (sha(f"RiskTrace-v1:{c}".encode()), c))
    if dict(zip(order, [i % 2 for i in range(len(order))])) != dict(zip(allocation.CERT, allocation.owner.eq(OWNER).astype(int))):
        raise ValueError("Allocation register does not follow the agreed hash rule")
    return allocation.loc[allocation.owner.eq(OWNER)].set_index("CERT")


def run_file(path):
    contract, rows = spec(), []
    raw = pd.read_csv(path, dtype={"CERT": str, "REPDTE": str})
    absent = set(contract["api"]["financial_fields"]) - set(raw.columns)
    if absent:
        raise SystemExit(f"Missing schema columns: {sorted(absent)}")
    key_checks(raw, None, set(owned_banks().index), rows)
    if not any(r["severity"] == "blocking" for r in rows):
        value_checks(derive(raw, contract), contract, rows)
    ledger = pd.DataFrame(rows, columns=LEDGER)
    print(ledger.groupby(["severity", "rule"]).size().to_string() if len(ledger) else "No issues")
    return int(ledger.severity.eq("blocking").any())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file")
    args = parser.parse_args()
    if args.file:
        sys.exit(run_file(args.file))
    contract, owned, rows = spec(), owned_banks(), []
    fields = contract["api"]["financial_fields"]
    manifest = read_json(ROOT / "data/manifests/ayush_sources.json")
    raw = current_records(manifest)
    everything = derive(raw, contract)
    if not everything.eligible.all():
        raise ValueError("Source filter returned an ineligible record")
    mine_raw = raw.loc[raw.CERT.astype(str).isin(owned.index)]
    expected = {(r.CERT, str(r.REPDTE)) for r in everything.loc[everything.CERT.isin(owned.index)].itertuples()}
    key_checks(mine_raw, expected, set(owned.index), rows)
    mine = everything.loc[everything.CERT.isin(owned.index)].copy()
    value_checks(mine, contract, rows)
    shared = everything.groupby("RSSDID").CERT.nunique()
    flagged = mine.loc[mine.RSSDID.isin(shared.index[shared > 1])]
    issue(rows, "shared_rssd", flagged, "RSSDID", flagged.RSSDID, "one CERT per RSSDID")

    # Agreement with the register that was fixed before this collection.
    counts = mine.groupby("CERT").agg(records=("row_id", "size"), usable=("usable_financials", "sum"),
                                      first=("report_date", "min"), last=("report_date", "max"), rssd_ids=("RSSDID", "nunique"),
                                      latest_name=("NAME", "last"))
    coverage = owned[["latest_name", "expected_eligible_records", "financial_usable_records"]].join(
        counts, rsuffix="_collected")
    coverage["complete"] = coverage.records.eq(coverage.expected_eligible_records)

    # Vintage: which quarters changed since the freeze, and which records can be shown to have changed.
    changed, replayed, saved = revised_rows(everything)
    own_changed = changed.loc[changed.CERT.isin(owned.index)]
    issue(rows, "source_revised", own_changed, "model ratios (saved forecast no longer reproduces)",
          own_changed.replayed, own_changed.saved)
    late = [x for m in manifest for x in m["records_added_since_freeze"]]
    for x in late:
        bank = mine.loc[mine.CERT.eq(str(x["CERT"])) & (mine.report_date > pd.Timestamp("2025-06-30"))]
        issue(rows, "failure_after_freeze", bank, "FAILDATE", x["FAILDATE"], "not in the frozen failure list")

    ledger = pd.DataFrame(rows, columns=LEDGER).sort_values(["severity", "rule", "CERT", "REPDTE", "field"])
    write_csv(ledger, OUTPUT / "discrepancy_ledger.csv")
    write_csv(ledger.groupby(["severity", "rule"]).agg(issues=("CERT", "size"), bank_quarters=("REPDTE", lambda s: len(
        set(zip(ledger.loc[s.index, "CERT"], s)))), banks=("CERT", "nunique")).reset_index(), OUTPUT / "ledger_summary.csv")
    write_csv(coverage.reset_index(), OUTPUT / "bank_coverage.csv")
    write_csv(changed[["CERT", "REPDTE", "NAME", "replayed", "saved"]].assign(
        owner=np.where(changed.CERT.isin(owned.index), OWNER, "Atharva Sheersh Pandey")), OUTPUT / "revised_records.csv")

    # The collection itself: raw values untouched, flags alongside.
    flags = ["accounting_valid", "range_valid", "usable_financials", "matches_freeze", "source_sha256"]
    collection = mine.sort_values(["CERT", "report_date"])[fields + flags]
    write_csv(collection, COLLECTION)

    # Same-value check against the frozen bytes for every quarter that could be restored.
    frozen = [r for m, part in frozen_iter() for r in part]
    frozen = derive(pd.DataFrame(frozen), contract).set_index("row_id")
    ours = mine.set_index("row_id")
    common = ours.index.intersection(frozen.index)
    a, b = ours.loc[common, fields], frozen.loc[common, fields]
    differences = int((~(a.eq(b) | (a.isna() & b.isna()))).to_numpy().sum())
    if differences:
        raise ValueError("Collected values differ from the frozen snapshot in an unchanged quarter")
    summary = dict(
        owner=OWNER, banks_allocated=len(owned), banks_collected=int(mine.CERT.nunique()), bank_quarters=len(mine),
        quarters=int(mine.report_date.nunique()), complete_banks=int(coverage.complete.sum()),
        usable_bank_quarters=int(mine.usable_financials.sum()),
        usable_count_matches_register=int(coverage.usable.eq(coverage.financial_usable_records).sum()),
        blocking_issues=int(ledger.severity.eq("blocking").sum()), ledger_rows=len(ledger),
        values_compared_with_freeze=int(a.size), value_differences_in_unchanged_quarters=differences,
        quarters_revised_since_freeze=[m["filters"][7:15] for m in manifest if m["group"] == "full" and m["endpoint"] == "financials"
                                       and not m["restored_matches_frozen"]],
        revision_replay=dict(test_records_replayed=replayed, saved_forecasts=saved, changed_records=len(changed),
                             changed_records_owned=len(own_changed)),
        failures_added_since_freeze=late, collection_path=COLLECTION.relative_to(ROOT).as_posix(),
        collection_sha256=sha(COLLECTION.read_bytes()), units="USD thousands; NETINC is year to date")
    write_json(OUTPUT / "summary.json", summary)
    provenance(OUTPUT, "python -m risktrace_ayush.check_data", dict(rules=RULES), [
        "Allocation recomputed from the hash rule", "Every allocated bank-quarter collected once",
        "Values equal the frozen snapshot in every restorable quarter", "Source totals equal returned rows"],
        ["Frozen values for the revised quarters are not recoverable from the public API",
         "Merger dates behind scale jumps need a structure-history source"],
        dict(source="FDIC BankFind Suite API", manifest="data/manifests/ayush_sources.json"))
    print({k: summary[k] for k in ["banks_collected", "bank_quarters", "blocking_issues", "ledger_rows", "revision_replay"]})
    sys.exit(int(summary["blocking_issues"] > 0))


def frozen_iter():
    """Frozen quarters whose exact bytes were restored."""
    restored = {m["frozen_path"] for m in read_json(ROOT / "data/manifests/ayush_sources.json") if m["restored_matches_frozen"]}
    for record in read_json(ROOT / "data/manifests/full_sources.json"):
        if record["endpoint"] == "financials" and record["path"] in restored:
            body = (ROOT / record["path"]).read_bytes()
            if sha(body) != record["sha256"]:
                raise ValueError("Restored source changed on disk")
            yield record, [r["data"] for r in json.loads(body)["data"]]


if __name__ == "__main__":
    main()
