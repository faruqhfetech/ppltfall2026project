"""Exploratory: week-by-week profiles around events (weeks -26..+26) with placebo bands."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import FINAL, ROOT, load_cases
from src.events import load, measures
from src.events.measures import day, week_of
from src.events.windows import forbidden

OUT = ROOT / "results" / "explore"
K = np.arange(-26, 27)
PRE = (K >= -26) & (K <= -5)


def weekly_series(cfg: dict, ev: pd.DataFrame, extra_cols: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """case -> DataFrame indexed by week-start day number, one column per measure."""
    ms = measures.load_real(cfg, ev)
    panel = pd.read_parquet(FINAL / "panel_country_week.parquet")
    gt_cols = [c for c in panel.columns if c.startswith("gt_") and not c.endswith(("_sd", "_n"))]
    gt_cols = [c for c in gt_cols if pd.api.types.is_numeric_dtype(panel[c])]
    if extra_cols:
        gt_cols += [c for c in extra_cols if c in panel and c not in gt_cols]
    lg = panel[["case_id", "week"] + gt_cols].copy()
    lg[gt_cols] = np.log1p(lg[gt_cols])
    # cross-country control: other countries, same week
    s, n = lg.groupby("week")[gt_cols].transform("sum"), lg.groupby("week")[gt_cols].transform("count")
    ctl = (s - lg[gt_cols].fillna(0)) / (n - lg[gt_cols].notna().astype(int))
    for c in gt_cols:
        lg[f"{c}_ctl"] = lg[c] - ctl[c]
    out = {}
    for case in load_cases():
        g = lg[lg["case_id"] == case.id].copy()
        g.index = [week_of(day(w)) for w in g["week"]]
        df = g.drop(columns=["case_id", "week"])
        for name in ["tor_relay", "tor_bridge"]:
            m = ms[case.id].get(name)
            if m is None:
                continue
            d = m.origin + np.arange(len(m.values))
            t = pd.Series(m.values, index=[week_of(int(x)) for x in d]).groupby(level=0).mean()
            df = df.join(t.rename(name), how="outer")
        out[case.id] = df.sort_index()
    return out


def profile(series: pd.Series, anchor: int) -> np.ndarray:
    """Weekly values at weeks K relative to the anchor's week, minus the pre-period mean."""
    w0 = week_of(anchor)
    v = series.reindex(w0 + 7 * K).to_numpy(float)
    if np.isfinite(v[PRE]).sum() < 0.5 * PRE.sum():
        return np.full(len(K), np.nan)
    return v - np.nanmean(v[PRE])


def placebo_anchors(df: pd.DataFrame, forb: np.ndarray) -> np.ndarray:
    lo, hi = df.index.min() + 7 * 26, df.index.max() - 7 * 26
    cand = np.arange(lo, hi, 7)
    if len(forb):
        a, b = cand[:, None] - 7 * 26, cand[:, None] + 7 * 26
        cand = cand[~((forb[None, :, 0] <= b) & (forb[None, :, 1] >= a)).any(axis=1)]
    return cand


def run(events: pd.DataFrame, all_events: pd.DataFrame, series: dict[str, pd.DataFrame], measure: str,
        cfg: dict, draws: int = 1000, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    prof, cases = [], []
    for r in events.itertuples():
        df = series.get(r.case_id)
        if df is None or measure not in df or df[measure].notna().sum() == 0:
            continue
        p = profile(df[measure], day(r.start))
        if np.isfinite(p).any():
            prof.append(p)
            cases.append(r.case_id)
    if not prof:
        return {"n": 0}
    P = np.vstack(prof)
    mean = np.nanmean(P, axis=0)
    # placebo pool per case; one draw per event
    pools = {}
    for c in set(cases):
        df = series[c]
        anchors = placebo_anchors(df[[measure]].dropna(), forbidden(all_events, c, cfg))
        pp = [profile(df[measure], int(a)) for a in anchors]
        pools[c] = np.vstack([x for x in pp if np.isfinite(x).any()]) if pp else np.empty((0, len(K)))
    sims = []
    for _ in range(draws):
        rows = [pools[c][rng.integers(len(pools[c]))] for c in cases if len(pools[c])]
        if rows:
            sims.append(np.nanmean(np.vstack(rows), axis=0))
    S = np.vstack(sims)
    return {"n": len(prof), "n_cases": len(set(cases)), "mean": mean, "lo": np.nanpercentile(S, 5, axis=0),
            "hi": np.nanpercentile(S, 95, axis=0), "placebo_mean": np.nanmean(S, axis=0),
            "pool_sizes": {c: len(v) for c, v in pools.items()}}


def plot(results: dict[str, dict], title: str, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [k for k, v in results.items() if v.get("n")]
    fig, axes = plt.subplots(len(names), 1, figsize=(7, 2.3 * len(names)), sharex=True, squeeze=False)
    for ax, name in zip(axes[:, 0], names):
        r = results[name]
        ax.fill_between(K, r["lo"], r["hi"], color="0.85", label="placebo 5-95%")
        ax.plot(K, r["mean"], color="C0", lw=1.6, label="events (mean)")
        ax.axvline(0, color="k", lw=0.8)
        ax.axhline(0, color="0.5", lw=0.6)
        ax.axvspan(-4, -0.5, color="C1", alpha=0.08)
        ax.set_title(f"{name}  (n = {r['n']} events, {r['n_cases']} countries)", fontsize=9)
        ax.set_ylabel("log change", fontsize=8)
    axes[-1, 0].set_xlabel("weeks relative to event")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    from src import config as C

    cfg = C.load()
    ev = load.read(cfg=cfg)
    sets = load.split(ev, cfg)
    series = weekly_series(cfg, ev)
    OUT.mkdir(parents=True, exist_ok=True)
    groups = {
        "communication_main": (sets["q13"][sets["q13"]["domain"] == "communication"],
                               ["tor_relay", "tor_bridge", "gt_circumvention__VPN", "gt_circumvention__VPN_ctl",
                                "gt_circumvention__proxy", "gt_circumvention__proxy_ctl"]),
        "financial_main": (sets["q13"][sets["q13"]["domain"] == "financial"],
                           ["gt_crypto__Bitcoin", "gt_crypto__Bitcoin_ctl", "gt_circumvention__VPN"]
                           + sorted({c for df in series.values() for c in df.columns
                                     if c.startswith("gt_fintopic__") and c.endswith("_ctl")})),
    }
    rows = []
    for gname, (evs, cols) in groups.items():
        cols = list(dict.fromkeys(cols))
        res = {m: run(evs, ev, series, m, cfg) for m in cols}
        plot(res, f"{gname.replace('_', ' ')} (exploratory)", OUT / f"profile_{gname}.png")
        for m, r in res.items():
            if not r.get("n"):
                continue
            for i, k in enumerate(K):
                rows.append((gname, m, int(k), r["n"], r["mean"][i], r["placebo_mean"][i], r["lo"][i], r["hi"][i]))
    pd.DataFrame(rows, columns=["group", "measure", "week", "n_events", "mean", "placebo_mean", "p05", "p95"]) \
        .to_csv(OUT / "profiles.csv", index=False)
    print("-> results/explore/")


if __name__ == "__main__":
    main()
