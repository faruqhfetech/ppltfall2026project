"""Exploratory: per-event window means and search-topic coverage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import FINAL
from src.events import load
from src.events.measures import day
from src.explore import event_profiles as E

BLOCKS = {"weeks_-4_-1": (-4, -1), "weeks_0_3": (0, 3), "weeks_4_11": (4, 11), "weeks_12_26": (12, 26)}
MEASURES = {
    "communication": ["gt_circumvention__VPN_ctl", "gt_circumvention__proxy_ctl", "tor_relay", "tor_bridge",
                      "gt_fintopic__usd_ctl", "gt_fintopic__exchange_rate_ctl"],
    "financial": ["gt_fintopic__usd_ctl", "gt_fintopic__exchange_rate_ctl", "gt_fintopic__gold_ctl",
                  "gt_crypto__Bitcoin_ctl", "gt_circumvention__VPN_ctl", "tor_relay"],
}


def blocks(events: pd.DataFrame, series: dict, group: str, measures: list[str]) -> pd.DataFrame:
    rows = []
    for m in measures:
        for r in events.itertuples():
            df = series.get(r.case_id)
            if df is None or m not in df:
                continue
            p = E.profile(df[m], day(r.start))
            row = {"group": group, "measure": m, "event_uid": r.event_uid, "case_id": r.case_id}
            for name, (a, b) in BLOCKS.items():
                sel = p[(E.K >= a) & (E.K <= b)]
                row[name] = float(np.nanmean(sel)) if np.isfinite(sel).any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(b: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (g, m), d in b.groupby(["group", "measure"]):
        for w in BLOCKS:
            x = d[w].dropna()
            ex = d.loc[~d["case_id"].isin(["MM", "SD"]), w].dropna()
            rows.append({"group": g, "measure": m, "window": w, "n_events": len(x), "mean": x.mean(),
                         "median": x.median(), "share_above_0": float((x > 0).mean()) if len(x) else np.nan,
                         "n_up": int((x > 0).sum()), "mean_without_MM_SD": ex.mean()})
    return pd.DataFrame(rows)


def topic_coverage() -> pd.DataFrame:
    p = pd.read_parquet(FINAL / "panel_country_week.parquet")
    cols = [c for c in p.columns if c.startswith("gt_fintopic__") and not c.endswith("_sd")]
    cov = p[p["case_id"] != "GH"].groupby("case_id")[cols].apply(lambda d: (d > 0).mean())
    cov.columns = [c.replace("gt_fintopic__", "") for c in cov.columns]
    return cov.reset_index()


def main() -> None:
    from src import config as C

    cfg = C.load()
    ev = load.read(cfg=cfg)
    q = load.split(ev, cfg)["q13"]
    series = E.weekly_series(cfg, ev)
    b = pd.concat([blocks(q[q["domain"] == g], series, g, ms) for g, ms in MEASURES.items()], ignore_index=True)
    E.OUT.mkdir(parents=True, exist_ok=True)
    b.to_csv(E.OUT / "event_blocks.csv", index=False)
    summarize(b).to_csv(E.OUT / "event_blocks_summary.csv", index=False)
    topic_coverage().to_csv(E.OUT / "topic_coverage.csv", index=False)
    print("-> results/explore/")


if __name__ == "__main__":
    main()
