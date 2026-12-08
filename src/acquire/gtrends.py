"""Google Trends terms: one term per request, pulled `repeats` times (averaged in cleaning)."""

from __future__ import annotations

import time
import tomllib

from src.common import CONFIG, RAW, Case, record


def _groups(case: Case) -> dict[str, list[str]]:
    cfg = tomllib.loads((CONFIG / "gtrends_keywords.toml").read_text(encoding="utf-8"))
    groups = dict(cfg["groups"])
    local = cfg["local"].get(case.id, [])
    if local:
        groups["local"] = local[:5]
    return groups, cfg["settings"]


def fetch(case: Case, overwrite: bool = False, repeats: int | None = None) -> None:
    from pytrends.request import TrendReq

    groups, settings = _groups(case)
    repeats = repeats or settings["repeats"]
    out_dir = RAW / "gtrends" / case.id
    out_dir.mkdir(parents=True, exist_ok=True)
    timeframe = f"{case.start} {case.end}"
    # pytrends' own retries break on urllib3 >= 2
    client = TrendReq(hl="en-US", tz=0, timeout=(10, 60), retries=0)

    # One term per request: joint requests share a 0-100 scale, so one spiking
    # term flattens the others to 0-1 (seen in the Sri Lanka test pull).
    singles = {f"{g}__{t.replace(' ', '_')}": [t] for g, ts in groups.items() for t in ts}
    for gname, terms in singles.items():
        for i in range(1, repeats + 1):
            out = out_dir / f"{case.id}_{gname}_{case.start}_{case.end}_pull{i:02d}.csv"
            if out.exists() and not overwrite:
                continue
            for attempt in range(4):
                try:
                    client.build_payload(terms, timeframe=timeframe, geo=case.iso2)
                    df = client.interest_over_time()
                    break
                except Exception as e:  # 429 rate limits surface as generic errors
                    if attempt == 3:
                        raise
                    wait = 60 * (attempt + 1)
                    print(f"  {case.id} {gname}: retry in {wait}s")
                    time.sleep(wait)
            if df.empty:
                print(f"  {case.id} {gname}: no data")
                break
            df.to_csv(out)
            record(out, "google_trends", f"geo={case.iso2}; timeframe={timeframe}; terms={terms}")
            print(f"  saved {out.name}")
            time.sleep(settings["sleep_seconds"])
