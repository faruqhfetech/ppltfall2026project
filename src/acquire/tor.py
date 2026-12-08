"""Tor Metrics users: relay, bridge and bridge by transport."""

from __future__ import annotations

import requests

from src.common import RAW, Case, record

BASE = "https://metrics.torproject.org"
SERIES = {
    "relay": "userstats-relay-country.csv",
    "bridge": "userstats-bridge-country.csv",
    "bridge_transport": "userstats-bridge-combined.csv",  # includes snowflake
}


def fetch_global(start: str = "2016-01-01", end: str | None = None, overwrite: bool = False) -> None:
    """Worldwide relay and bridge users, used to remove network-wide artifacts."""
    from datetime import date

    end = end or str(date.today())
    out_dir = RAW / "tor"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ["relay", "bridge"]:
        out = out_dir / f"ALL_{name}_{start}_{end}.csv"
        if out.exists() and not overwrite:
            continue
        r = requests.get(f"{BASE}/{SERIES[name]}", params={"start": start, "end": end, "country": "all"}, timeout=120)
        r.raise_for_status()
        out.write_bytes(r.content)
        record(out, "tor_metrics", r.url)
        print(f"  saved {out.name}")


def fetch(case: Case, overwrite: bool = False) -> None:
    out_dir = RAW / "tor"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, endpoint in SERIES.items():
        out = out_dir / f"{case.id}_{name}_{case.start}_{case.end}.csv"
        if out.exists() and not overwrite:
            print(f"  skip {out.name}")
            continue
        params = {"start": case.start, "end": case.end, "country": case.iso2.lower()}
        r = requests.get(f"{BASE}/{endpoint}", params=params, timeout=120)
        r.raise_for_status()
        out.write_bytes(r.content)
        record(out, "tor_metrics", r.url)
        print(f"  saved {out.name}")


def fetch_full(case: Case, start: str = "2016-01-01", end: str = "2026-09-30", overwrite: bool = False) -> None:
    """Full-history series (2016-) -> data/raw/tor_full/."""
    out_dir = RAW / "tor_full"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, endpoint in SERIES.items():
        out = out_dir / f"{case.id}_{name}_{start}_{end}.csv"
        if out.exists() and not overwrite:
            print(f"  skip {out.name}")
            continue
        params = {"start": start, "end": end, "country": case.iso2.lower()}
        r = requests.get(f"{BASE}/{endpoint}", params=params, timeout=120)
        r.raise_for_status()
        out.write_bytes(r.content)
        record(out, "tor_metrics", r.url)
        print(f"  saved {out.name}")
