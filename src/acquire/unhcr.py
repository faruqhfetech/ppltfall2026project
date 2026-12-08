"""UNHCR refugees, asylum-seekers and IDPs by country of origin."""

from __future__ import annotations

import json

import requests

from src.common import RAW, record

# UNHCR uses its own country codes, which differ from ISO3 for several
# countries (e.g. Egypt = ARE, Sudan = SUD; NGR is Niger, not Nigeria).
UNHCR_CODE = {"LK": "LKA", "LB": "LEB", "SD": "SUD", "ET": "ETH", "MM": "MYA",
              "PK": "PAK", "EG": "ARE", "GH": "GHA", "KE": "KEN", "NG": "NIG"}


def fetch(iso2_codes: list[str], overwrite: bool = False) -> None:
    out_dir = RAW / "unhcr"
    out_dir.mkdir(parents=True, exist_ok=True)
    for code in sorted(set(iso2_codes)):
        out = out_dir / f"{code}_by_origin.json"
        if out.exists() and not overwrite:
            continue
        params = {"coo": UNHCR_CODE[code], "yearFrom": 2014, "yearTo": 2025, "limit": 1000}
        r = requests.get("https://api.unhcr.org/population/v1/population/", params=params, timeout=120)
        r.raise_for_status()
        out.write_text(json.dumps(r.json()), encoding="utf-8")
        record(out, "unhcr", r.url)
        print(f"  saved {out.name}")
