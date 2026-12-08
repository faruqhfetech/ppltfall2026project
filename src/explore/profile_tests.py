"""Exploratory: placebo p-values for the event-profile windows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C
from src.events import load
from src.events.measures import day
from src.events.windows import forbidden
from src.explore import event_profiles as E

WINDOWS = {"anticipation": (-4, -1), "response": (0, 3), "weeks_4_11": (4, 11), "weeks_12_26": (12, 26)}


def block(P: np.ndarray, a: int, b: int) -> np.ndarray:
    return np.nanmean(P[..., (E.K >= a) & (E.K <= b)], axis=-1)


def test(evs, all_ev, series, m, cfg, draws=2000, seed=1) -> list[dict]:
    rng = np.random.default_rng(seed)
    prof, cases = [], []
    for r in evs.itertuples():
        df = series.get(r.case_id)
        if df is None or m not in df:
            continue
        p = E.profile(df[m], day(r.start))
        if np.isfinite(p).any():
            prof.append(p)
            cases.append(r.case_id)
    if len(prof) < 3:
        return []
    P = np.vstack(prof)
    pools = {}
    for c in set(cases):
        df = series[c]
        anchors = E.placebo_anchors(df[[m]].dropna(), forbidden(all_ev, c, cfg))
        pp = [E.profile(df[m], int(a)) for a in anchors]
        pp = [x for x in pp if np.isfinite(x).any()]
        if pp:
            pools[c] = np.vstack(pp)
    keep = [i for i, c in enumerate(cases) if c in pools]   # events in countries with no placebo window dropped
    P, cases = P[keep], [cases[i] for i in keep]
    if len(cases) < 3:
        return []
    out = []
    for w, (a, b) in WINDOWS.items():
        obs_each = block(P, a, b)
        obs = np.nanmean(obs_each)
        pb = {c: block(v, a, b) for c, v in pools.items()}
        pb = {c: v[np.isfinite(v)] for c, v in pb.items()}
        sims = np.array([np.nanmean([pb[c][rng.integers(len(pb[c]))] for c in cases]) for _ in range(draws)])
        out.append({"measure": m, "window": w, "n_events": len(cases), "n_countries": len(set(cases)),
                    "mean": obs, "median": float(np.nanmedian(obs_each)), "share_up": float(np.mean(obs_each > 0)),
                    "placebo_mean": float(np.nanmean(sims)), "p_one_sided": float((1 + np.sum(sims >= obs)) / (1 + draws)),
                    "min_pool": min(len(v) for v in pools.values())})
    return out


def main() -> None:
    cfg = C.load()
    ev = load.read(cfg=cfg)
    sets = load.split(ev, cfg)
    series = E.weekly_series(cfg, ev)
    groups = {"communication": (sets["q13"]["domain"] == "communication"),
              "financial": (sets["q13"]["domain"] == "financial")}
    measures = ["tor_relay", "tor_bridge", "gt_circumvention__VPN_ctl", "gt_circumvention__proxy_ctl",
                "gt_crypto__Bitcoin_ctl", "gt_fintopic__usd_ctl", "gt_fintopic__exchange_rate_ctl",
                "gt_fintopic__gold_ctl", "gt_fintopic__tether_ctl", "gt_fintopic__binance_ctl",
                "gt_fintopic__bitcoin_ctl"]
    rows = []
    for g, sel in groups.items():
        for m in measures:
            for r in test(sets["q13"][sel], ev, series, m, cfg):
                rows.append({"events": g, **r})
    out = pd.DataFrame(rows)
    out.to_csv(E.OUT / "profile_tests.csv", index=False)
    print("-> results/explore/profile_tests.csv")


if __name__ == "__main__":
    main()
