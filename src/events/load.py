"""Read and validate the event file; build the main and robustness sets."""

from __future__ import annotations

import pandas as pd

from src.common import ROOT

COLUMNS = ["event_uid", "case_id", "domain", "source_type", "subtype", "scope", "start",
           "start_precision", "end", "predictability", "verified", "evidence_url",
           "evidence_quote", "note"]
ALLOWED = {
    "domain": {"communication", "financial"},
    "source_type": {"restriction", "failure", "non_state", "unclear"},
    "scope": {"national", "regional"},
    "start_precision": {"exact", "within_week", "unknown"},
    "predictability": {"predictable", "sudden", "unclear"},
    "verified": {"yes", "partial", "no"},
}
DATED = {"exact", "within_week"}


def validate(ev: pd.DataFrame) -> pd.DataFrame:
    """Check columns and codes; parse dates."""
    missing = set(COLUMNS) - set(ev.columns)
    if missing:
        raise ValueError(f"event file lacks columns: {sorted(missing)}")
    ev = ev.copy()
    for col, ok in ALLOWED.items():
        bad = set(ev[col].dropna().str.strip()) - ok - {""}  # blank = not established
        if bad:
            raise ValueError(f"{col}: unexpected values {sorted(bad)}")
        ev[col] = ev[col].str.strip()
    if ev["event_uid"].duplicated().any():
        raise ValueError("duplicate event_uid")
    ev["start"] = pd.to_datetime(ev["start"])
    ev["end"] = pd.to_datetime(ev["end"].where(ev["end"] != ""))
    return ev.reset_index(drop=True)


def read(path: str | None = None, cfg: dict | None = None) -> pd.DataFrame:
    path = path or cfg["events"]["event_file"]
    return validate(pd.read_csv(ROOT / path, dtype=str, keep_default_na=False))


def clean_runup(ev: pd.DataFrame, weeks: int, same_domain: bool) -> pd.Series:
    """True if no other event in the case starts in the previous `weeks` weeks."""
    others = ev[ev["source_type"].isin(["restriction", "failure"]) & (ev["verified"] != "no")]
    out = pd.Series(True, index=ev.index)
    for i, e in ev.iterrows():
        o = others[(others["case_id"] == e["case_id"]) & (others.index != i)]
        if same_domain:
            o = o[o["domain"] == e["domain"]]
        lo = e["start"] - pd.Timedelta(weeks=weeks)
        out[i] = not ((o["start"] >= lo) & (o["start"] < e["start"])).any()
    return out


def split(ev: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Event sets: q13 (Q1-Q3), q4 (Q4), robust (all verified)."""
    usable = (ev["start_precision"].isin(DATED) & (ev["source_type"] != "unclear")
              & ((ev["domain"] == "financial") | (ev["scope"] == "national")))
    weeks, yes = cfg["events"]["clean_runup_weeks"], ev["verified"] == "yes"
    sets = {"q13": ev[usable & yes & clean_runup(ev, weeks, True)],
            "q4": ev[usable & yes & clean_runup(ev, weeks, False)],
            "robust": ev[usable & ev["verified"].isin(["yes", "partial"])]}
    return {k: v.reset_index(drop=True) for k, v in sets.items()}
