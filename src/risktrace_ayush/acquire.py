"""Collect the official FDIC responses and restore the frozen snapshot where it is unchanged.

    python -m risktrace_ayush.acquire

Downloads go to data/raw/ayush_vintage. A response is written to its frozen path only if the
restored bytes reproduce the SHA-256 recorded before this collection existed.
"""
from __future__ import annotations

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from .common import RAW_NEW, ROOT, drop_newest_failures, frozen_bytes, read_json, sha, write_json


def download(record):
    path = RAW_NEW / record["path"].rsplit("/", 1)[1]
    stamp = path.with_suffix(".retrieved.json")
    if not (path.exists() and stamp.exists()):
        request = urllib.request.Request(record["url"], headers={"Accept": "application/json",
                                                                 "User-Agent": "python-client/1.0"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    body = response.read()
                json.loads(body)
                break
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        write_json(stamp, {"retrieved_utc": datetime.now(timezone.utc).isoformat()})
    return path.read_bytes(), read_json(stamp)["retrieved_utc"]


def process(item):
    group, record = item
    body, retrieved = download(record)
    meta, removed = json.loads(body)["meta"], []
    restored = frozen_bytes(record, body)
    if record["endpoint"] == "failures":
        restored, removed = drop_newest_failures(record, restored)
    match = sha(restored) == record["sha256"]
    target = ROOT / record["path"]
    if match and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(restored)
    return dict(group=group, endpoint=record["endpoint"], filters=record["parameters"]["filters"], url=record["url"],
                retrieved_utc=retrieved, source_index=meta["index"], total=meta["total"], frozen_total=record["total"],
                sha256=sha(body), frozen_sha256=record["sha256"], restored_matches_frozen=match,
                records_added_since_freeze=removed, frozen_path=record["path"])


def main():
    items = [(group, record) for group in ["full", "gap_validation"]
             for record in read_json(ROOT / f"data/manifests/{group}_sources.json")]
    with ThreadPoolExecutor(5) as pool:
        result = list(pool.map(process, items))
    write_json(ROOT / "data/manifests/ayush_sources.json", result)
    changed = [r["filters"][:15] for r in result if not r["restored_matches_frozen"]]
    print(f"{len(result) - len(changed)}/{len(result)} responses restore the frozen bytes; revised: {changed}")


if __name__ == "__main__":
    main()
