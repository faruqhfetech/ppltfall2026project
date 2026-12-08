"""Fragile States Index yearly files (2024 is downloaded by hand)."""

from __future__ import annotations

import re

import requests

from src.common import RAW, record

PAGE = "https://fragilestatesindex.org/excel/"
HEADERS = {"User-Agent": "Mozilla/5.0"}  # the site returns 403 to the default requests agent


def fetch(overwrite: bool = False) -> None:
    out_dir = RAW / "fsi"
    out_dir.mkdir(parents=True, exist_ok=True)
    html = requests.get(PAGE, headers=HEADERS, timeout=60).text
    links = sorted(set(re.findall(r'https?://[^"\']+\.xlsx?', html)))
    years = {}
    for url in links:
        m = re.search(r"(20\d\d)", url.rsplit("/", 1)[-1])
        if m:
            years[int(m.group(1))] = url
    for year, url in sorted(years.items()):
        out = out_dir / f"fsi-{year}.xlsx"
        if out.exists() and not overwrite:
            continue
        r = requests.get(url, headers=HEADERS, timeout=120)
        r.raise_for_status()
        out.write_bytes(r.content)
        record(out, "fsi", url)
        print(f"  saved {out.name}")
    missing = [y for y in range(2006, 2026) if y not in years]
    if missing:
        print(f"  download by hand: {missing}")
