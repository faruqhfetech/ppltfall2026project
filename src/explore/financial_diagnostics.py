"""Exploratory: why the financial exit index does not measure currency exit."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import FINAL, RAW, ROOT

OUT = ROOT / "results" / "explore"


def _cross_country_control(p: pd.DataFrame, col: str) -> pd.DataFrame:
    """log1p(col) and the leave-one-out mean of the other countries in the same week."""
    p = p.copy()
    p["lb"] = np.log1p(p[col])
    tot = p.groupby("week")["lb"].agg(["sum", "count"])
    p = p.join(tot, on="week")
    p["loo"] = (p["sum"] - p["lb"].fillna(0)) / (p["count"] - p["lb"].notna().astype(int))
    p["adj"] = p["lb"] - p["loo"]
    return p.drop(columns=["sum", "count"])


def _pre(sig: pd.DataFrame, cid: str, col: str, cfg: dict) -> pd.Series:
    """A case's series over the pre-reference window ([window] pre_weeks)."""
    lo, hi = cfg["window"]["pre_weeks"]
    d = sig[(sig["case_id"] == cid) & sig["weeks_to_trigger"].between(lo, hi)]
    if col not in d:
        return pd.Series(dtype=float)
    return d.set_index("weeks_to_trigger")[col]


def shift_decomposition(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    from src.indices.breaks import detect

    s = pd.read_parquet(FINAL / "signals.parquet")
    s = s[~s["excluded"].astype(bool)]  # index rule: shutdown weeks + buffer set aside
    crypto = [c for c in s.columns if c.startswith("z_gt_crypto")]
    s["crypto_only"] = s[crypto].mean(axis=1, skipna=True)
    s["fx_only"] = s["z_fx_depreciation"]
    p = _cross_country_control(pd.read_parquet(FINAL / "panel_country_week.parquet"), "gt_crypto__Bitcoin")
    s = s.merge(p[["case_id", "week", "adj", "lb", "loo"]], on=["case_id", "week"], how="left")
    rows = []
    for cid in sorted(s["case_id"].unique()):
        r = {"case_id": cid}
        for col, name in [("fin_index", "financial_index"), ("fx_only", "fx_depreciation_only"),
                          ("crypto_only", "crypto_searches_only"), ("adj", "bitcoin_minus_other_countries")]:
            x = _pre(s, cid, col, cfg)
            r[name] = detect(x, cfg, bootstrap=False).first_up if x.notna().sum() >= 20 else np.nan
        rows.append(r)
    corr = (s.groupby("case_id").apply(lambda d: d["lb"].corr(d["loo"]), include_groups=False)
            .rename("corr_with_other_countries").reset_index())
    return pd.DataFrame(rows), corr


def bitcoin_event_windows(cfg: dict, draws: int = 2000, seed: int = 1) -> pd.DataFrame:
    from src.events import load, measures, pipeline
    from src.events.measures import from_series

    ev = load.read(cfg=cfg)
    sets = load.split(ev, cfg)
    ms = measures.load_real(cfg, ev)
    p = _cross_country_control(pd.read_parquet(FINAL / "panel_country_week.parquet"), "gt_crypto__Bitcoin")
    ctl = {}
    for cid, d in ms.items():
        d = dict(d)
        if "gt_crypto__Bitcoin" in d:
            q = p[p["case_id"] == cid].set_index("week")["adj"].dropna()
            d["gt_crypto__Bitcoin"] = from_series("gt_crypto__Bitcoin", q, "week")
        ctl[cid] = d
    rows = []
    for label, msx in [("as_frozen", ms), ("cross_country_control", ctl)]:
        res = pipeline.analyze(msx, ev, sets["q13"], cfg)
        d, pl = res["scores"], res["placebo_scores"]
        f = d[(d["ev_domain"] == "financial") & (d["measure"] == "gt_crypto__Bitcoin")]
        rng = np.random.default_rng(seed)
        for w in ["anticipation", "response", "persistence"]:
            e = f[f["window"] == w].dropna(subset=["change"])
            q = pl[(pl["measure"] == "gt_crypto__Bitcoin") & (pl["window"] == w)
                   & pl["case_id"].isin(e["case_id"])].dropna(subset=["change"])
            diff = e["change"].mean() - q["change"].mean()
            x = np.r_[e["change"], q["change"]]
            c = np.r_[e["case_id"], q["case_id"]]
            lab = np.r_[np.ones(len(e), bool), np.zeros(len(q), bool)]
            null = np.empty(draws)
            for i in range(draws):
                lp = lab.copy()
                for k in np.unique(c):
                    j = np.flatnonzero(c == k)
                    lp[j] = rng.permutation(lab[j])
                null[i] = x[lp].mean() - x[~lp].mean()
            rows.append({"version": label, "window": w, "n_events": len(e),
                         "event_minus_placebo": diff, "share_events_above_0": float((e["change"] > 0).mean()),
                         "p_within_case_permutation": float((1 + (null >= diff).sum()) / (1 + draws))})
    return pd.DataFrame(rows)


def bitcoin_monthly() -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pd.read_parquet(FINAL / "panel_country_week.parquet")
    p = p[p["case_id"] != "SD"]  # no Bitcoin search volume in Sudan
    p = _cross_country_control(p, "gt_crypto__Bitcoin")
    p["fx"] = p["fx_parallel_lcu_per_usd"].fillna(p["fx_lcu_per_usd"])
    m = p.groupby(["case_id", "month"]).agg(adj=("adj", "mean"), fx=("fx", "last")).reset_index()
    m["dep"] = m.groupby("case_id")["fx"].transform(lambda x: np.log(x).diff())
    m["dadj"] = m.groupby("case_id")["adj"].diff()
    lags = []
    for lag in [-2, -1, 0, 1, 2]:
        x = m.groupby("case_id")["dep"].shift(lag)
        lags.append({"lag_months": lag, "pooled_corr_change_vs_depreciation": m["dadj"].corr(x)})
    m["high_dep"] = m["dep"] > 0.05
    hi = []
    for cid, d in m.dropna(subset=["adj"]).groupby("case_id"):
        hi.append({"case_id": cid, "n_months_dep_over_5pct": int(d["high_dep"].sum()),
                   "level_high_minus_other": (d.loc[d["high_dep"], "adj"].mean() - d.loc[~d["high_dep"], "adj"].mean())
                   if d["high_dep"].any() else np.nan})
    return pd.DataFrame(lags), pd.DataFrame(hi)


def p2p_coverage() -> pd.DataFrame:
    from src.acquire.p2p_tulips import CURRENCIES

    rows = []
    for plat in ["localbitcoins", "paxful"]:
        for cid, ccy in CURRENCIES.items():
            f = RAW / "p2p" / f"{plat}_{ccy}.csv"
            if not f.exists():
                rows.append({"platform": plat, "case_id": cid, "currency": ccy, "available": False})
                continue
            d = pd.read_csv(f, parse_dates=["date"])
            v = d[(d["chart"] == 0) & (d["trace_no"] == 3)]  # daily USD-equivalent volume
            nz = v[v["value"] > 0]
            w = v[(v["date"] >= "2019-01-01") & (v["date"] < "2022-08-01")]
            rows.append({"platform": plat, "case_id": cid, "currency": ccy, "available": True,
                         "nonzero_days": len(nz), "first_nonzero": nz["date"].min(), "last_nonzero": nz["date"].max(),
                         "usd_volume_2019_2022": w["value"].sum(), "share_days_nonzero_2019_2022": (w["value"] > 0).mean()})
    return pd.DataFrame(rows)


def main() -> None:
    from src import config as C

    cfg = C.load()
    OUT.mkdir(parents=True, exist_ok=True)
    dec, corr = shift_decomposition(cfg)
    dec.to_csv(OUT / "fin_shift_decomposition.csv", index=False)
    corr.to_csv(OUT / "fin_global_correlation.csv", index=False)
    bitcoin_event_windows(cfg).to_csv(OUT / "fin_bitcoin_event_windows.csv", index=False)
    lags, hi = bitcoin_monthly()
    lags.to_csv(OUT / "fin_bitcoin_monthly_lags.csv", index=False)
    hi.to_csv(OUT / "fin_bitcoin_high_depreciation.csv", index=False)
    p2p_coverage().to_csv(OUT / "p2p_coverage.csv", index=False)
    print("-> results/explore/")


if __name__ == "__main__":
    main()
