"""Peer-to-peer bitcoin trading by currency (LocalBitcoins, Paxful) from UsefulTulips, to Aug 2022."""

from __future__ import annotations

import json
import re
import time

import pandas as pd
import requests

from src.common import RAW, record

BASE = "https://www.usefultulips.org/"
CURRENCIES = {"LK": "LKR", "LB": "LBP", "SD": "SDG", "ET": "ETB", "MM": "MMK",
              "PK": "PKR", "EG": "EGP", "GH": "GHS", "KE": "KES", "NG": "NGN"}
PAGES = {"localbitcoins": "{c}_Page.html", "paxful": "paxful_{c}_Page.html"}


def parse(html: str) -> pd.DataFrame:
    """All traces of all Plotly.newPlot calls on a page."""
    dec, rows = json.JSONDecoder(), []
    for k, m in enumerate(re.finditer(r"Plotly\.newPlot\(\s*'[^']*',\s*", html)):
        traces, _ = dec.raw_decode(html, m.end())
        for j, tr in enumerate(traces):
            if "x" in tr and "y" in tr:
                rows.append(pd.DataFrame({"chart": k, "trace_no": j, "trace": tr.get("name", ""),
                                          "type": tr.get("type", ""), "date": tr["x"], "value": tr["y"]}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["chart", "trace_no", "trace", "type", "date", "value"])


def main() -> None:
    out = RAW / "p2p"
    out.mkdir(parents=True, exist_ok=True)
    for platform, pat in PAGES.items():
        for ccy in CURRENCIES.values():
            url = BASE + pat.format(c=ccy)
            f = out / f"{platform}_{ccy}.csv"
            if f.exists():
                continue
            r = requests.get(url, timeout=120)
            if r.status_code != 200:
                print(f"  {platform} {ccy}: HTTP {r.status_code}")
                continue
            d = parse(r.text)
            d.to_csv(f, index=False)
            record(f, "usefultulips", url)
            print(f"  saved {f.name}")
            time.sleep(3)


if __name__ == "__main__":
    main()
