"""OONI daily reachability counts (tor, psiphon, web_connectivity)."""

from __future__ import annotations

import json
import time

import requests

from src.common import RAW, Case, record

API = "https://api.ooni.io/api/v1/aggregation"
TESTS = ["tor", "psiphon", "web_connectivity"]


def fetch(case: Case, overwrite: bool = False) -> None:
    out_dir = RAW / "ooni"
    out_dir.mkdir(parents=True, exist_ok=True)
    for test in TESTS:
        out = out_dir / f"{case.id}_{test}_{case.start}_{case.end}.json"
        if out.exists() and not overwrite:
            continue
        params = {"probe_cc": case.iso2, "test_name": test, "since": str(case.start),
                  "until": str(case.end), "axis_x": "measurement_start_day"}
        r = requests.get(API, params=params, timeout=300)
        r.raise_for_status()
        out.write_text(json.dumps(r.json()), encoding="utf-8")
        record(out, "ooni", r.url)
        print(f"  saved {out.name}")
        time.sleep(2)
