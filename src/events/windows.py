"""Change scores per event or placebo window (window mean minus baseline, seasonally adjusted)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.events.measures import Measure, day, week_of

WINDOWS = ["anticipation", "response", "persistence"]


@dataclass(frozen=True)
class Unit:
    uid: str
    case_id: str
    start: int
    resp: int | None


def units_from_events(ev: pd.DataFrame) -> list[Unit]:
    out = []
    for r in ev.itertuples():
        start = day(r.start)
        if r.domain == "communication" and r.subtype == "full":
            resp = day(r.end) + 1 if pd.notna(r.end) else None
        else:
            resp = start
        out.append(Unit(r.event_uid, r.case_id, start, resp))
    return out


def forbidden(ev: pd.DataFrame, case_id: str, cfg: dict) -> np.ndarray:
    """Day intervals [start - before, end + after] around every event of a case."""
    e = ev[(ev["case_id"] == case_id) & (ev["verified"] != "no")]
    b, a = 7 * cfg["events"]["placebo_exclude_before_weeks"], 7 * cfg["events"]["placebo_exclude_after_weeks"]
    rows = [(day(r.start) - b, (day(r.end) if pd.notna(r.end) else day(r.start)) + a) for r in e.itertuples()]
    return np.array(rows, dtype=np.int64).reshape(-1, 2)


def span(u: Unit, cfg: dict, shift: int = 0) -> tuple[int, int]:
    w = cfg["events"]
    end = (u.resp if u.resp is not None else u.start) + 7 * (w["persistence"][1] + 1) - 1
    return u.start + 7 * w["baseline"][0] + shift, end + shift


def overlaps(lo: int, hi: int, intervals: np.ndarray) -> bool:
    return bool(len(intervals) and ((intervals[:, 0] <= hi) & (intervals[:, 1] >= lo)).any())


def window_mean(m: Measure, anchor: int, k: list[int], min_cov: float) -> float:
    """Mean of m over weeks k[0]..k[1] relative to the week starting at `anchor`."""
    if m.grain == "day":
        i0, n = anchor + 7 * k[0] - m.origin, 7 * (k[1] - k[0] + 1)
    else:
        i0, n = (week_of(anchor) - m.origin) // 7 + k[0], k[1] - k[0] + 1
    x = m.values[max(i0, 0):max(i0 + n, 0)]
    ok = np.isfinite(x)
    if ok.sum() < min_cov * n:
        return np.nan
    return float(x[ok].mean())


def raw_changes(m: Measure, u: Unit, cfg: dict, shift: int = 0) -> dict[str, float]:
    w, cov = cfg["events"], cfg["events"]["min_coverage"]
    s = u.start + shift
    base = window_mean(m, s, w["baseline"], cov)
    out = {"anticipation": window_mean(m, s, w["anticipation"], cov) - base}
    for name in ["response", "persistence"]:
        out[name] = (window_mean(m, u.resp + shift, w[name], cov) - base) if u.resp is not None else np.nan
    return out


def score(measures: dict[str, Measure], units: list[Unit], forb: np.ndarray, cfg: dict,
          seasonal: bool = True) -> pd.DataFrame:
    """Long table: uid, measure, window, raw, season (median other-year change), n_years, change."""
    rows = []
    maxy = cfg["events"]["seasonal_max_years"]
    shifts = [s * j * 365 for j in range(1, 11) for s in (-1, 1)]
    for u in units:
        free = [sh for sh in shifts if not overlaps(*span(u, cfg, sh), forb)] if seasonal else []
        for name, m in measures.items():
            raw = raw_changes(m, u, cfg)
            other = {w: [] for w in WINDOWS}
            for sh in free:
                c = raw_changes(m, u, cfg, sh)
                for w in WINDOWS:
                    if np.isfinite(c[w]) and len(other[w]) < maxy:
                        other[w].append(c[w])
            for w in WINDOWS:
                season = float(np.median(other[w])) if other[w] else 0.0
                rows.append((u.uid, u.case_id, name, m.domain, w, raw[w], season, len(other[w]),
                             raw[w] - season))
    cols = ["uid", "case_id", "measure", "domain", "window", "raw", "season", "n_years", "change"]
    return pd.DataFrame(rows, columns=cols).astype({"raw": float, "season": float, "change": float})
