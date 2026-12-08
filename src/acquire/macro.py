"""World Bank GEM: monthly official exchange rate and reserves."""

from __future__ import annotations

import json

import requests

from src.common import RAW, record

INDICATORS = {"DPANUSSPB": "fx_lcu_per_usd", "TOTRESV": "reserves_usd_mn"}


def fetch(iso2_codes: list[str], overwrite: bool = False) -> None:
    out_dir = RAW / "macro"
    out_dir.mkdir(parents=True, exist_ok=True)
    for code in sorted(set(iso2_codes)):
        for ind, label in INDICATORS.items():
            out = out_dir / f"{code}_{label}.json"
            if out.exists() and not overwrite:
                continue
            url = f"https://api.worldbank.org/v2/country/{code}/indicator/{ind}"
            params = {"source": 15, "format": "json", "date": "2014M01:2026M12", "per_page": 1000}
            r = requests.get(url, params=params, timeout=120)
            r.raise_for_status()
            payload = r.json()
            if len(payload) < 2 or not payload[1]:
                print(f"  {code} {label}: no data")
                continue
            out.write_text(json.dumps(payload), encoding="utf-8")
            record(out, "worldbank_gem", r.url)
            print(f"  saved {out.name}")
