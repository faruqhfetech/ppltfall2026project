"""IODA outage signals, fetched in 90-day chunks."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone

import requests

from src.common import RAW, Case, record

BASE = "https://api.ioda.inetintel.cc.gatech.edu/v2/signals/raw/country"
CHUNK = timedelta(days=90)


def _ts(d) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())


def fetch(case: Case, overwrite: bool = False) -> None:
    out_dir = RAW / "ioda" / case.id
    out_dir.mkdir(parents=True, exist_ok=True)
    cur = case.start
    while cur < case.end:
        nxt = min(cur + CHUNK, case.end)
        out = out_dir / f"{case.id}_{cur}_{nxt}.json"
        if out.exists() and not overwrite:
            cur = nxt
            continue
        url = f"{BASE}/{case.iso2}"
        params = {"from": _ts(cur), "until": _ts(nxt)}
        for attempt in range(3):
            try:
                r = requests.get(url, params=params, timeout=180)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(10 * (attempt + 1))
        payload = r.json()
        if payload.get("error"):
            raise RuntimeError(f"IODA error for {case.id} {cur}: {payload['error']}")
        out.write_text(json.dumps(payload), encoding="utf-8")
        record(out, "ioda", r.url)
        print(f"  saved {out.name}")
        time.sleep(1)  # be polite
        cur = nxt
