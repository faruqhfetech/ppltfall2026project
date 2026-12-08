"""Events + measures -> change scores -> Q1-Q4."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.events import placebo, tests, windows
from src.events.measures import Measure


def scores(measures: dict[str, dict[str, Measure]], all_events: pd.DataFrame, analysed: pd.DataFrame,
           cfg: dict, rng: np.random.Generator, seasonal: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Event and placebo score tables for every case with measures."""
    ev_rows, pl_rows = [], []
    units = windows.units_from_events(analysed)
    for cid, ms in measures.items():
        if not ms:
            continue
        forb = windows.forbidden(all_events, cid, cfg)
        ev_rows.append(windows.score(ms, [u for u in units if u.case_id == cid], forb, cfg, seasonal))
        pl_rows.append(windows.score(ms, placebo.sample(cid, ms, forb, cfg, rng), forb, cfg, seasonal))
    return pd.concat(ev_rows, ignore_index=True), pd.concat(pl_rows, ignore_index=True)


def analyze(measures: dict[str, dict[str, Measure]], all_events: pd.DataFrame, analysed: pd.DataFrame,
            cfg: dict, seed: int | None = None, seasonal: bool = True,
            q4: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Q1-Q3 on `analysed`; Q4 restricted to events in `q4` (a subset) if given."""
    rng = np.random.default_rng(cfg["events"]["seed"] if seed is None else seed)
    sc_ev, sc_pl = scores(measures, all_events, analysed, cfg, rng, seasonal)
    q4_uids = set(q4["event_uid"]) if q4 is not None else None
    return tests.run(sc_ev, sc_pl, analysed, cfg, rng, q4_uids)
