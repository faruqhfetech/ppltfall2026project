"""Country exit indices from standardized components -> data/final/signals.parquet."""

from __future__ import annotations

import glob

import numpy as np
import pandas as pd

from src.clean.sources import week_start
from src.common import FINAL, INTERIM, RAW, load_cases


# helpers

def _global_tor_weekly() -> pd.DataFrame:
    out = None
    for name in ["relay", "bridge"]:
        f = glob.glob(str(RAW / "tor" / f"ALL_{name}_*.csv"))[0]
        d = pd.read_csv(f, comment="#", parse_dates=["date"])
        w = d.groupby(week_start(d["date"]))["users"].mean().rename(f"global_tor_{name}")
        out = w.to_frame() if out is None else out.join(w, how="outer")
    return out.rename_axis("week").reset_index()


def _restriction_flags(case_id: str, cfg: dict) -> pd.DataFrame:
    """Weekly exclusion flag (restriction + buffer) and restriction-legacy covariate."""
    d = pd.read_parquet(INTERIM / f"{case_id}_daily.parquet")
    d = d.set_index("date").sort_index()
    col = {"national": "kio_ordered_national", "all": "kio_ordered",
           "national_full": "kio_ordered_national_full"}[cfg["signals"]["exclude_scope"]]
    flag = d[col].fillna(0).astype(int)
    buffer = cfg["signals"]["buffer_days"]
    # excluded: restriction active or ended within `buffer` days
    excl = flag.rolling(buffer + 1, min_periods=1).max().astype(int)
    legacy = d["kio_ordered"].fillna(0).rolling(cfg["signals"]["legacy_weeks"] * 7, min_periods=1).sum()
    wk = week_start(pd.Series(d.index, index=d.index))
    return pd.DataFrame({"excluded": excl.groupby(wk.values).max(),
                         "legacy": legacy.groupby(wk.values).last()}).rename_axis("week").reset_index()


def _zscore(s: pd.Series, base: pd.Series) -> pd.Series:
    b = s[base]
    sd = b.std()
    if not np.isfinite(sd) or sd == 0 or b.notna().sum() < 8:
        return pd.Series(np.nan, index=s.index)
    return (s - b.mean()) / sd


# components

def components(p: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Raw (transformed, not yet standardized) exit components and benchmarks for one case."""
    c = pd.DataFrame(index=p.index)
    # informational: Tor, relative to global Tor use
    for name in ["relay", "bridge"]:
        c[f"tor_{name}"] = np.log1p(p[f"tor_{name}_per100k_net"]) - np.log(p[f"global_tor_{name}"])
    # OONI: drop Tor components in weeks where Tor was probably blocked
    blocked = p.get("ooni_tor_anom_share", pd.Series(np.nan, index=p.index)) > cfg["signals"]["ooni_block_share"]
    c.loc[blocked, ["tor_relay", "tor_bridge"]] = np.nan
    # Google Trends terms
    for col in [x for x in p.columns if x.startswith("gt_") and not x.endswith("_sd")]:
        c[col] = np.log1p(p[col])
    # financial: 12-month log change of the exchange rate
    c["fx_depreciation"] = p["fx_dep_12m"]
    # benchmarks
    if "reserves_drop_12m" in p:
        c["reserves_change"] = p["reserves_drop_12m"]
    c["acled_fatalities"] = np.log1p(p["acled_fatalities"])
    viol = [x for x in ["acled_battles", "acled_violence_against_civilians"] if x in p]
    c["acled_violence"] = np.log1p(p[viol].sum(axis=1))
    voice = [x for x in ["acled_protests", "acled_riots"] if x in p]
    c["acled_voice"] = np.log1p(p[voice].sum(axis=1))
    return c


def build_case(p: pd.DataFrame, flags: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    p = p.merge(flags, on="week", how="left").reset_index(drop=True)
    p["excluded"] = p["excluded"].fillna(0).astype(int)
    comp = components(p, cfg)
    lo, hi = cfg["window"]["baseline_weeks"]
    base = p["weeks_to_trigger"].between(lo, hi)

    out = p[["case_id", "group", "pathway", "week", "weeks_to_trigger", "excluded", "legacy"]].copy()
    sig = cfg["signals"]
    used = {"informational": [], "financial": []}
    for kind in ["informational", "financial"]:
        for name in sig[kind]:
            if name not in comp:
                continue
            x = comp[name]
            if name.startswith("gt_"):
                b = p.loc[base, name] if name in p else pd.Series(dtype=float)
                if b.notna().sum() == 0 or (b > 0).mean() < sig["gt_min_nonzero"]:
                    continue  # too little search volume in the baseline year
            z = _zscore(x, base)
            if z.notna().sum() == 0:
                continue
            out[f"z_{name}"] = z
            used[kind].append(name)
    for kind, idx in [("informational", "info_index"), ("financial", "fin_index")]:
        cols = [f"z_{n}" for n in used[kind]]
        out[idx] = out[cols].mean(axis=1) if cols else np.nan
        out.loc[out["excluded"] == 1, idx] = np.nan
    for name in ["fx_depreciation", "reserves_change", "acled_fatalities", "acled_violence", "acled_voice"]:
        if name in comp:
            out[f"bm_{name}"] = comp[name]
    out.attrs["used"] = used
    return out


def to_month(sig: pd.DataFrame) -> pd.DataFrame:
    """Monthly grain ([signals] grain = "month"): mean of weekly values."""
    s = sig.copy()
    s["month"] = s["week"].dt.to_period("M").dt.to_timestamp()
    num = s.select_dtypes("number").columns.drop("weeks_to_trigger")
    m = s.groupby(["case_id", "group", "pathway", "month"])[list(num)].mean().reset_index()
    first = s.groupby(["case_id", "month"])["weeks_to_trigger"].min().reset_index()
    return m.merge(first, on=["case_id", "month"]).rename(columns={"month": "week"})


def build(cfg: dict, panel: pd.DataFrame | None = None, flags: dict | None = None,
          triggers: dict | None = None) -> pd.DataFrame:
    """Build signals for every case. `panel`/`flags` can be passed in (e.g. synthetic data)."""
    if panel is None:
        panel = pd.read_parquet(FINAL / "panel_country_week.parquet")
        panel = panel.merge(_global_tor_weekly(), on="week", how="left")
    if triggers:  # alternative reference dates: recompute weeks_to_trigger
        for cid, t in triggers.items():
            m = panel["case_id"] == cid
            t0 = week_start(pd.Series([pd.Timestamp(t)])).iloc[0]
            panel.loc[m, "weeks_to_trigger"] = (panel.loc[m, "week"] - t0).dt.days // 7
    keep = set(cfg["cases"]["collapse"]) | set(cfg["cases"]["near_miss"]) | set(cfg["cases"]["reserve"])
    frames, used = [], {}
    for cid in sorted(set(panel["case_id"]) & keep):
        f = flags[cid] if flags else _restriction_flags(cid, cfg)
        s = build_case(panel[panel["case_id"] == cid], f, cfg)
        used[cid] = s.attrs["used"]
        frames.append(s)
    sig = pd.concat(frames, ignore_index=True)
    if cfg["signals"]["grain"] == "month":
        sig = to_month(sig)
    sig.attrs["used"] = used
    return sig


def main(cfg: dict) -> pd.DataFrame:
    sig = build(cfg)
    sig.to_parquet(FINAL / "signals.parquet", index=False)
    rows = [{"case_id": c, "informational": ", ".join(u["informational"]), "financial": ", ".join(u["financial"])}
            for c, u in sig.attrs["used"].items()]
    pd.DataFrame(rows).to_csv(FINAL / "signal_components_used.csv", index=False)
    print("-> data/final/signals.parquet")
    return sig
