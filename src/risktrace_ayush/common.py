"""Paths, provenance and the hash-verified development panel shared by every step."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW_NEW = ROOT / "data/raw/ayush_vintage"
OWNER = "Ayush Sinha"
FEATURES = ["equity_ratio", "cash_ratio", "loan_ratio", "securities_ratio", "noncurrent_ratio"]
FOLDS = [f"annual_{year}" for year in range(2012, 2021)]
DEV_END = pd.Timestamp("2020-12-31")
SEEDS = {"logistic": [11], "xgboost": [11, 29, 47]}


def sha(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n",
                    encoding="utf8", newline="\n")


def write_csv(frame, path):
    """Deterministic bytes: LF newlines and a zeroed gzip timestamp."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = frame.to_csv(index=False, lineterminator="\n").encode("utf8")
    path.write_bytes(gzip.compress(body, mtime=0) if path.suffix == ".gz" else body)


def spec():
    return yaml.safe_load((ROOT / "configs/data_spec.yaml").read_text(encoding="utf8"))


def git_state():
    def run(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return dict(code_commit=run("rev-parse", "HEAD"),
                code_clean=not run("status", "--porcelain", "--", "src", "configs"))


def provenance(directory, command, configuration, checks, unresolved, dataset=None):
    """The handoff record requested in the allocation, one per output directory."""
    directory = Path(directory)
    outputs = [dict(path=p.relative_to(ROOT).as_posix(), sha256=sha(p.read_bytes()), bytes=p.stat().st_size)
               for p in sorted(directory.rglob("*")) if p.is_file() and p.name != "provenance.json"]
    write_json(directory / "provenance.json", dict(
        command=command, **git_state(), configuration=configuration, dataset=dataset,
        environment=dict(python=platform.python_version(), lock_sha256=sha((ROOT / "uv.lock").read_bytes()),
                         versions={n: version(n) for n in ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "torch"]}),
        outputs=outputs, checks_passed=checks, unresolved=unresolved))


def frozen_bytes(record, body):
    """Undo the index relabelling of a later API response; the caller must check the digest.

    Every response echoes the name and build time of the search index that served it. The
    frozen manifest recorded both, so an otherwise unchanged response can be restored exactly.
    """
    new, old = json.loads(body)["meta"]["index"], record["source_index"]
    for key in ["name", "createTimestamp"]:
        body = body.replace(new[key].encode(), old[key].encode(), 1)
    return body


def drop_newest_failures(record, body):
    """Remove failure records appended after the freeze (they are last in FAILDATE order)."""
    rows = json.loads(body)["data"]
    extra = len(rows) - record["total"]
    if extra <= 0:
        return body, []
    for row in rows[-extra:]:
        encoded = json.dumps(row, separators=(",", ":"), ensure_ascii=False).encode()
        body = body.replace(b"," + encoded, b"", 1)
    for key in [b'"total":', b'"count":']:
        body = body.replace(key + str(len(rows)).encode(), key + str(record["total"]).encode(), 1)
    return body, [r["data"] for r in rows[-extra:]]


def frozen_records(last_report=None):
    """Yield (manifest record, rows) for frozen sources, refusing any digest mismatch."""
    for record in read_json(ROOT / "data/manifests/full_sources.json"):
        if last_report and record["endpoint"] == "financials":
            if pd.Timestamp(record["parameters"]["filters"][7:15]) > last_report:
                continue
        body = (ROOT / record["path"]).read_bytes()
        if sha(body) != record["sha256"]:
            raise ValueError(f"Not the frozen source bytes: {record['path']}")
        yield record, [r["data"] for r in json.loads(body)["data"]]


def derive(raw, contract):
    """Independent derivation of ratios and usability flags from raw USD-thousand fields."""
    f = raw.copy()
    f["CERT"] = f.CERT.astype(int).astype(str)
    f["report_date"] = pd.to_datetime(f.REPDTE.astype(str), format="%Y%m%d")
    assets = f.ASSET.where(f.ASSET > 0)
    f["equity_ratio"] = f.EQTOT / assets
    f["cash_ratio"] = f.CHBAL / assets
    f["loan_ratio"] = f.LNLSNET / assets
    f["securities_ratio"] = f.SC / assets
    f["noncurrent_ratio"] = f.NCLNLS / f.LNLSGR.where(f.LNLSGR > 0)
    f["uninsured_domestic_ratio"] = f.DEPUNINS / f.DEPDOM.where(f.DEPDOM > 0)
    f["balance_residual"] = f.ASSET - f.LIAB - f.EQTOT
    f["accounting_valid"] = f.balance_residual.abs() <= np.maximum(5, 1e-5 * f.ASSET)
    slack = 1.00001
    f["range_valid"] = (
        (f[["DEP", "CHBAL", "LNLSNET", "LNLSGR", "NCLNLS", "SC"]] >= 0).all(axis=1)
        & (f.CHBAL + f.LNLSNET + f.SC <= f.ASSET * slack) & (f.NCLNLS <= f.LNLSGR)
        & (f.LNLSNET <= f.LNLSGR) & (f.DEP <= f.LIAB * slack))
    f["usable_financials"] = f.accounting_valid & f.range_valid & f[FEATURES].notna().all(axis=1)
    f["row_id"] = f.CERT + "_" + f.REPDTE.astype(str)
    low, high = contract["asset_min_thousands"], contract["asset_max_exclusive_thousands"]
    f["eligible"] = (f.ASSET >= low) & (f.ASSET < high) & f.BKCLASS.isin(contract["bank_classes"])
    return f.sort_values(["report_date", "CERT"]).reset_index(drop=True)


def label(frame, failures, contract, cutoff):
    """Twelve-month failure label with an assumed 60-day reporting lag and censoring."""
    first = {}
    for row in failures:
        if row["RESTYPE1"] in contract["failure_types"]:
            key, day = str(int(row["CERT"])), pd.Timestamp(row["FAILDATE"])
            first[key] = min(day, first.get(key, day))
    f = frame.copy()
    f["availability_date"] = f.report_date + pd.Timedelta(days=contract["availability_lag_days"])
    f["horizon_end_12m"] = f.availability_date + pd.DateOffset(months=contract["horizon_months"])
    f["failure_date"] = pd.to_datetime(f.CERT.map(first))
    f["already_failed"] = f.failure_date <= f.availability_date
    y = pd.Series(np.nan, index=f.index)
    y[f.horizon_end_12m <= cutoff] = 0.0
    y[(f.failure_date > f.availability_date) & (f.failure_date <= f.horizon_end_12m) & (f.failure_date <= cutoff)] = 1.0
    f["label_12m"] = y.where(~f.already_failed)
    by_bank = f.sort_values(["CERT", "report_date"])
    quarter = by_bank.report_date.dt.year * 4 + by_bank.report_date.dt.quarter
    grouped = by_bank.CERT
    reset = quarter.groupby(grouped).diff().ne(1) | by_bank.RSSDID.ne(by_bank.groupby("CERT").RSSDID.shift())
    f["history_reset"] = reset.reindex(f.index)
    return f


def roles():
    meta = read_json(ROOT / "data/manifests/analysis_v1.json")
    body = (ROOT / meta["split_keys_path"]).read_bytes()
    if sha(body) != meta["split_keys_sha256"]:
        raise ValueError("Frozen split keys changed")
    return pd.read_csv(io.BytesIO(gzip.decompress(body)))


def preprocessing():
    meta = read_json(ROOT / "data/manifests/analysis_v1.json")
    body = (ROOT / "artifacts/analysis/preprocessing.json").read_text(encoding="utf8").encode()
    if sha(body) != meta["preprocessing_sha256"]:
        raise ValueError("Frozen preprocessing changed")
    return json.loads(body)


def member(panel, role_keys, fold, role):
    keys = role_keys.loc[role_keys.fold.eq(fold) & role_keys.role.eq(role), "row_id"]
    chosen = panel.loc[panel.row_id.isin(set(keys))]
    if len(chosen) != len(keys):
        raise ValueError(f"{fold}/{role}: {len(keys) - len(chosen)} frozen keys absent from the panel")
    return chosen


def standardize(frame, prep):
    x = frame[prep["features"]].to_numpy(float)
    x = np.where(np.isnan(x), prep["median"], x)
    return (x - np.array(prep["mean"])) / np.array(prep["scale"])


def development():
    """Reports through 2020Q4 rebuilt from frozen bytes, with frozen keys and transforms."""
    contract, financial, failures, cutoff = spec(), [], None, None
    for record, rows in frozen_records(DEV_END):
        if record["endpoint"] == "failures":
            failures, cutoff = rows, pd.Timestamp(record["source_index"]["createTimestamp"][:10])
        else:
            financial.extend(rows)
    panel = label(derive(pd.DataFrame(financial), contract), failures, contract, cutoff)
    keys, prep = roles(), preprocessing()
    for fold in FOLDS:
        ordered = "\n".join(member(panel, keys, fold, "train").row_id).encode()
        if sha(ordered) != prep[fold]["training_keys_sha256"]:
            raise ValueError(f"{fold}: training membership does not match the freeze")
    meta = read_json(ROOT / "data/manifests/analysis_v1.json")
    dataset = dict(parent=meta["dataset_id"], scope="development reports 2010Q1-2020Q4",
                   rows=len(panel), banks=int(panel.CERT.nunique()), outcome_cutoff=str(cutoff.date()),
                   source="frozen FDIC response bytes, SHA-256 verified per file",
                   panel_sha256=sha(panel[["row_id", *FEATURES, "label_12m"]].to_csv(index=False, lineterminator="\n").encode()))
    return panel, keys, prep, dataset


def hash_sample(frame, per_quarter, salt=""):
    """Outcome-independent selection: lowest SHA-256 of the row key in each quarter."""
    order = frame.row_id.map(lambda key: sha((salt + key).encode()))
    return (frame.assign(_order=order).sort_values(["report_date", "_order"])
            .groupby("report_date").head(per_quarter).drop(columns="_order"))
