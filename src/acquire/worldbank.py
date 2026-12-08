"""World Bank internet use and population (to normalize Tor users)."""

from __future__ import annotations

import json

import requests

from src.common import RAW, record

INDICATORS = ["IT.NET.USER.ZS", "SP.POP.TOTL"]


def fetch(iso2_codes: list[str], overwrite: bool = False) -> None:
    out_dir = RAW / "worldbank"
    out_dir.mkdir(parents=True, exist_ok=True)
    countries = ";".join(sorted(set(iso2_codes)))
    for ind in INDICATORS:
        out = out_dir / f"{ind}.json"
        if out.exists() and not overwrite:
            print(f"  skip {out.name}")
            continue
        url = f"https://api.worldbank.org/v2/country/{countries}/indicator/{ind}"
        r = requests.get(url, params={"format": "json", "date": "2010:2025", "per_page": 2000}, timeout=120)
        r.raise_for_status()
        out.write_text(json.dumps(r.json()), encoding="utf-8")
        record(out, "worldbank", r.url)
        print(f"  saved {out.name}")
