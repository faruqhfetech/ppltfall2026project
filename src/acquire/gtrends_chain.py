"""Re-pull low-volume Trends terms in overlapping 2-year windows and chain-link them."""

from __future__ import annotations

import time
import tomllib

import numpy as np
import pandas as pd

from src.common import CONFIG, FINAL, RAW, load_cases, record

WINDOW, STEP = 104, 78  # weeks


def flagged(cfg: dict) -> list[tuple[str, str]]:
    p = pd.read_parquet(FINAL / "panel_country_week.parquet")
    lo, hi = cfg["window"]["baseline_weeks"]
    b = p[p["weeks_to_trigger"].between(lo, hi)]
    s = cfg["signals"]
    keep = set(cfg["cases"]["collapse"] + cfg["cases"]["near_miss"] + cfg["cases"]["reserve"])
    out = []
    for col in [c for c in p.columns if c.startswith("gt_") and not c.endswith("_sd")]:
        if col not in s["informational"] + s["financial"]:
            continue
        for cid, g in b.groupby("case_id"):
            if cid not in keep:
                continue
            x = g[col].dropna()
            if len(x) and (x > 0).mean() >= s["gt_min_nonzero"] and x.median() <= s["gt_spike_median"]:
                out.append((cid, col))
    return out


def _chain(windows: list[pd.Series]) -> pd.Series:
    out = windows[0].copy()
    for w in windows[1:]:
        ov = out.index.intersection(w.index)
        a, b = out.loc[ov].mean(), w.loc[ov].mean()
        ratio = a / b if b > 0 else 1.0
        w = w * ratio
        out = pd.concat([out, w[~w.index.isin(ov)]])
    out = out.sort_index()
    return out / out.max() * 100 if out.max() > 0 else out


def fetch(cfg: dict, overwrite: bool = False) -> None:
    from pytrends.request import TrendReq

    kw = tomllib.loads((CONFIG / "gtrends_keywords.toml").read_text(encoding="utf-8"))["settings"]
    cases = {c.id: c for c in load_cases()}
    out_dir = RAW / "gtrends_chain"
    out_dir.mkdir(parents=True, exist_ok=True)
    client = TrendReq(hl="en-US", tz=0, timeout=(10, 60), retries=0)
    for cid, col in flagged(cfg):
        term = col.split("__", 1)[1].replace("_", " ")
        out = out_dir / f"{cid}__{col.split('__', 1)[1]}.csv"
        if out.exists() and not overwrite:
            continue
        c = cases[cid]
        start, end = pd.Timestamp(c.start), pd.Timestamp(c.end)
        windows, w0 = [], start
        while w0 < end:
            w1 = min(w0 + pd.Timedelta(weeks=WINDOW), end)
            pulls = []
            for _ in range(kw["repeats"]):
                for attempt in range(4):
                    try:
                        client.build_payload([term], timeframe=f"{w0.date()} {w1.date()}", geo=c.iso2)
                        d = client.interest_over_time()
                        break
                    except Exception as e:
                        if attempt == 3:
                            raise
                        print(f"  {cid} {term}: retry")
                        time.sleep(60 * (attempt + 1))
                if not d.empty:
                    pulls.append(d[term].astype(float))
                time.sleep(kw["sleep_seconds"])
            if pulls:
                windows.append(pd.concat(pulls, axis=1).mean(axis=1))
            if w1 >= end:
                break
            w0 = w0 + pd.Timedelta(weeks=STEP)
        chained = _chain(windows).rename("value").rename_axis("week")
        chained.to_csv(out)
        record(out, "google_trends_chain", f"geo={c.iso2}; term={term}; {len(windows)} windows of {WINDOW}w, step {STEP}w")
        print(f"  saved {out.name}")
