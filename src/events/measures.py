"""Per-case measures on a day grid: daily Tor (log, relative to global Tor) and weekly Trends (log1p)."""

from __future__ import annotations

import glob
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.common import FINAL, INTERIM, RAW, load_cases

TOR = {"tor_relay": "tor_relay_per100k_net", "tor_bridge": "tor_bridge_per100k_net"}


def day(x) -> int:
    """Date -> integer day number (days since 1970-01-01)."""
    return int(np.datetime64(pd.Timestamp(x).date(), "D").astype(np.int64))


def week_of(d: int) -> int:
    """Day number of the Sunday on or before day d (matches sources.week_start)."""
    return d - (d + 4) % 7


@dataclass
class Measure:
    name: str
    domain: str
    grain: str          # "day" or "week"
    origin: int         # day number of the first point (a Sunday for weekly)
    values: np.ndarray  # log scale, NaN = missing

    @property
    def span(self) -> tuple[int, int]:
        ok = np.flatnonzero(np.isfinite(self.values))
        step = 1 if self.grain == "day" else 7
        if not len(ok):
            return (self.origin, self.origin - 1)
        return self.origin + ok[0] * step, self.origin + ok[-1] * step + step - 1


def domain_of(name: str) -> str:
    return "financial" if name.startswith("gt_crypto") else "communication"


def from_series(name: str, s: pd.Series, grain: str) -> Measure:
    """Dense Measure from a date-indexed series (already on the log scale)."""
    s = s.dropna()
    d = np.array([day(x) for x in s.index])
    step = 1 if grain == "day" else 7
    origin = int(d.min()) if grain == "day" else week_of(int(d.min()))
    vals = np.full((int(d.max()) - origin) // step + 1, np.nan)
    vals[(d - origin) // step] = s.to_numpy(float)
    return Measure(name, domain_of(name), grain, origin, vals)


def shutdown_days(events: pd.DataFrame, case_id: str) -> list[tuple[int, int]]:
    """Inclusive day ranges of full communication shutdowns (start..end) for a case."""
    e = events[(events["case_id"] == case_id) & (events["domain"] == "communication")
               & (events["subtype"] == "full")]
    return [(day(r.start), day(r.end) if pd.notna(r.end) else day(r.start)) for r in e.itertuples()]


def mask_shutdowns(m: Measure, ranges: list[tuple[int, int]]) -> Measure:
    """Set full-shutdown days to missing (daily measures only)."""
    if m.grain != "day":
        return m
    v = m.values.copy()
    for a, b in ranges:
        i0, i1 = max(a - m.origin, 0), min(b - m.origin + 1, len(v))
        if i1 > i0:
            v[i0:i1] = np.nan
    return Measure(m.name, m.domain, m.grain, m.origin, v)


def log_pos(x: pd.Series) -> pd.Series:
    """log(x) with non-positive values treated as missing."""
    return np.log(x.where(x > 0))


def keep_terms(weekly: pd.DataFrame, base: pd.Series, min_nonzero: float) -> list[str]:
    """Trends terms with enough non-zero baseline weeks (config [signals] gt_min_nonzero)."""
    keep = []
    for c in [c for c in weekly.columns if c.startswith("gt_")]:
        b = weekly.loc[base, c]
        if b.notna().sum() and (b > 0).mean() >= min_nonzero:
            keep.append(c)
    return keep


def _global_tor() -> pd.DataFrame:
    out = {}
    for name in ["relay", "bridge"]:
        f = glob.glob(str(RAW / "tor" / f"ALL_{name}_*.csv"))[0]
        d = pd.read_csv(f, comment="#", parse_dates=["date"])
        out[f"tor_{name}"] = d.set_index("date")["users"]
    return pd.DataFrame(out)


def _tor_full(case) -> pd.DataFrame:
    """Daily Tor users per 100k internet users, full history."""
    from src.clean.panel import _internet_users_daily

    cols = {}
    for name in ["relay", "bridge"]:
        f = glob.glob(str(RAW / "tor_full" / f"{case.id}_{name}_2*.csv"))[0]
        cols[f"tor_{name}"] = pd.read_csv(f, comment="#", parse_dates=["date"]).set_index("date")["users"]
    d = pd.DataFrame(cols).sort_index()
    ann = pd.read_parquet(FINAL / "panel_country_year.parquet")
    net = _internet_users_daily(case, ann, d.index).to_numpy()
    for name in ["relay", "bridge"]:
        d[f"tor_{name}_per100k_net"] = d[f"tor_{name}"] / net * 1e5
    return d


def load_real(cfg: dict, events: pd.DataFrame) -> dict[str, dict[str, Measure]]:
    """All measures for all cases."""
    glob_tor = _global_tor()
    panel = pd.read_parquet(FINAL / "panel_country_week.parquet")
    sig, win = cfg["signals"], cfg["window"]
    terms = [t for t in sig["informational"] + sig["financial"] if t.startswith("gt_")]
    out: dict[str, dict[str, Measure]] = {}
    for case in load_cases():
        ms: dict[str, Measure] = {}
        if cfg["events"].get("tor_full_history") and glob.glob(str(RAW / "tor_full" / f"{case.id}_*")):
            d = _tor_full(case)  # GH (excluded case, no events) has no full-history files
        else:
            d = pd.read_parquet(INTERIM / f"{case.id}_daily.parquet").set_index("date").sort_index()
        g = glob_tor.reindex(d.index)
        for name, col in TOR.items():
            m = from_series(name, log_pos(d[col] / g[name]), "day")
            ms[name] = mask_shutdowns(m, shutdown_days(events, case.id))
        p = panel[panel["case_id"] == case.id].set_index("week").sort_index()
        p = p[[t for t in terms if t in p.columns]]
        wk = (p.index - pd.Timestamp(case.trigger)).days // 7
        base = pd.Series((wk >= win["baseline_weeks"][0]) & (wk <= win["baseline_weeks"][1]), index=p.index)
        for t in keep_terms(p, base, sig["gt_min_nonzero"]):
            ms[t] = from_series(t, np.log1p(p[t]), "week")
        out[case.id] = ms
    return out
