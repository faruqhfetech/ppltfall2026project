"""Exploratory: search demand vs monthly currency depreciation (within-country slopes)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import FINAL, RAW, ROOT, load_cases

OUT = ROOT / "results" / "explore"
LAGS = [-2, -1, 0, 1, 2, 3]


P2P_OK = {"NG", "KE", "EG", "PK", "LK", "GH"}   # currencies with real P2P volume (see results/explore/p2p_coverage.csv)


def p2p_monthly() -> pd.DataFrame:
    """Monthly P2P volume and premium per case (to Aug 2022)."""
    from src.acquire.p2p_tulips import CURRENCIES

    rows = []
    for case in load_cases():
        if case.id not in P2P_OK:
            continue
        ccy = CURRENCIES[case.id]
        vol, prem = [], []
        for plat in ["localbitcoins", "paxful"]:
            f = RAW / "p2p" / f"{plat}_{ccy}.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f, parse_dates=["date"])
            # chart 0: trace 3 = volume, trace 5 = premium (%)
            v = d[(d["chart"] == 0) & (d["trace_no"] == 3)]
            vol.append(v.set_index("date")["value"])
            q = d[(d["chart"] == 0) & (d["trace_no"] == 5)]
            prem.append(q.set_index("date")["value"])
        v = pd.concat(vol, axis=1).sum(axis=1, min_count=1)
        v = v[v.index < "2022-08-01"]
        mv = v.resample("MS").sum(min_count=1)
        pr = pd.concat(prem).groupby(level=0).mean().resample("MS").mean()
        rows.append(pd.DataFrame({"case_id": case.id, "month": mv.index, "p2p_volume": mv.to_numpy(),
                                  "p2p_premium": pr.reindex(mv.index).to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def monthly(measures: list[str]) -> pd.DataFrame:
    p = pd.read_parquet(FINAL / "panel_country_week.parquet")
    cols = [m for m in measures if m in p]
    lg = p[["case_id", "month"] + cols].copy()
    lg[cols] = np.log1p(lg[cols])
    m = lg.groupby(["case_id", "month"])[cols].mean().reset_index()
    s, n = m.groupby("month")[cols].transform("sum"), m.groupby("month")[cols].transform("count")
    ctl = (s - m[cols].fillna(0)) / (n - m[cols].notna().astype(int))
    for c in cols:
        m[f"{c}_ctl"] = m[c] - ctl[c]
    fx = p.assign(fx=p["fx_parallel_lcu_per_usd"].fillna(p["fx_lcu_per_usd"])) \
        .groupby(["case_id", "month"])["fx"].last().reset_index()
    m = m.merge(fx, on=["case_id", "month"], how="left")
    pp = p2p_monthly()
    pp["p2p_volume"] = np.log1p(pp["p2p_volume"])
    s2, n2 = pp.groupby("month")["p2p_volume"].transform("sum"), pp.groupby("month")["p2p_volume"].transform("count")
    pp["p2p_volume_ctl"] = pp["p2p_volume"] - (s2 - pp["p2p_volume"].fillna(0)) / (n2 - pp["p2p_volume"].notna().astype(int))
    m = m.merge(pp, on=["case_id", "month"], how="left").sort_values(["case_id", "month"])
    m["dep"] = m.groupby("case_id")["fx"].transform(lambda x: np.log(x).diff())
    return m


def _slope(d: pd.DataFrame, y: str, x: str) -> float:
    """Within-country (demeaned) OLS slope."""
    d = d[[y, x, "case_id"]].dropna()
    if len(d) < 10:
        return np.nan
    yy = d[y] - d.groupby("case_id")[y].transform("mean")
    xx = d[x] - d.groupby("case_id")[x].transform("mean")
    v = (xx ** 2).sum()
    return float((xx * yy).sum() / v) if v > 0 else np.nan


def run(m: pd.DataFrame, y: str, B: int = 1000, seed: int = 1) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    cases = m["case_id"].unique()
    for lag in LAGS:
        d = m.copy()
        d["x"] = d.groupby("case_id")["dep"].shift(lag)   # lag > 0: depreciation k months earlier
        d = d[d[y].notna() & d["x"].notna()]
        ok = [c for c in cases if (d["case_id"] == c).sum() >= 12 and d.loc[d["case_id"] == c, y].std() > 0]
        d = d[d["case_id"].isin(ok)]
        est = _slope(d, y, "x")
        # slope = sum(Sxy) / sum(Sxx): bootstrap needs only per-country sums
        sxy, sxx = {}, {}
        for c, g in d.groupby("case_id"):
            xx, yy = g["x"] - g["x"].mean(), g[y] - g[y].mean()
            sxy[c], sxx[c] = float((xx * yy).sum()), float((xx ** 2).sum())
        boots = []
        for _ in range(B):
            pick = rng.choice(ok, len(ok))
            den = sum(sxx[c] for c in pick)
            boots.append(sum(sxy[c] for c in pick) / den if den > 0 else np.nan)
        b = np.array(boots, float)
        b = b[np.isfinite(b)]
        # effect of a 10% monthly depreciation, in log points of search interest
        rows.append({"measure": y, "lag_months": lag, "n_countries": len(ok), "n_months": len(d),
                     "slope": est, "ci_lo": np.quantile(b, 0.025) if len(b) else np.nan,
                     "ci_hi": np.quantile(b, 0.975) if len(b) else np.nan,
                     "effect_of_10pct_dep": 0.1 * est})
    return rows


def main() -> None:
    p = pd.read_parquet(FINAL / "panel_country_week.parquet")
    base = [c for c in p.columns if c.startswith(("gt_fintopic__", "gt_crypto__")) and not c.endswith("_sd")]
    m = monthly(base)
    rows = []
    for y in base + [f"{c}_ctl" for c in base] + ["p2p_volume", "p2p_volume_ctl", "p2p_premium"]:
        if y in m:
            rows += run(m, y)
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "fx_exposure.csv", index=False)
    print("-> results/explore/fx_exposure.csv")


if __name__ == "__main__":
    main()
