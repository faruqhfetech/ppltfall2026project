"""Google Trends topics ([topics_financial] in config/gtrends_keywords.toml)."""

from __future__ import annotations

import sys
import time
import tomllib

from src.common import CONFIG, RAW, load_cases, record


def fetch(case, topics: dict[str, str], repeats: int, sleep: float) -> None:
    from pytrends.request import TrendReq

    out_dir = RAW / "gtrends" / case.id
    out_dir.mkdir(parents=True, exist_ok=True)
    timeframe = f"{case.start} {case.end}"
    client = TrendReq(hl="en-US", tz=0, timeout=(10, 60), retries=0)
    for name, mid in topics.items():
        for i in range(1, repeats + 1):
            out = out_dir / f"{case.id}_fintopic__{name}_{case.start}_{case.end}_pull{i:02d}.csv"
            if out.exists():
                continue
            for attempt in range(5):
                try:
                    client.build_payload([mid], timeframe=timeframe, geo=case.iso2)
                    df = client.interest_over_time()
                    break
                except Exception as e:  # 429 rate limits surface as generic errors
                    if attempt == 4:
                        raise
                    wait = 60 * (attempt + 1)
                    print(f"  {case.id} {name}: retry in {wait}s", flush=True)
                    time.sleep(wait)
            if df.empty:
                print(f"  {case.id} {name}: no data", flush=True)
                break
            df = df.rename(columns={mid: name})
            df.to_csv(out)
            record(out, "google_trends", f"geo={case.iso2}; timeframe={timeframe}; topic={mid} ({name})")
            print(f"  saved {out.name}", flush=True)
            time.sleep(sleep)


def main(ids: list[str]) -> None:
    cfg = tomllib.loads((CONFIG / "gtrends_keywords.toml").read_text(encoding="utf-8"))
    topics, st = cfg["topics_financial"], cfg["settings"]
    for case in load_cases():
        if ids and case.id not in ids:
            continue
        print(f"[{case.id}]", flush=True)
        fetch(case, topics, st["repeats"], st["sleep_seconds"])


if __name__ == "__main__":
    main(sys.argv[1:])
