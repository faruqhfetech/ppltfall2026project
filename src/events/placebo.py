"""Non-overlapping, event-free placebo windows."""

from __future__ import annotations

import numpy as np

from src.events.measures import Measure
from src.events.windows import Unit


def data_span(measures: dict[str, Measure]) -> tuple[int, int]:
    spans = [m.span for m in measures.values()]
    return min(s[0] for s in spans), max(s[1] for s in spans)


def sample(case_id: str, measures: dict[str, Measure], forb: np.ndarray, cfg: dict,
           rng: np.random.Generator) -> list[Unit]:
    """Random greedy packings of placebo anchors; keep the packing with most windows."""
    w = cfg["events"]
    lo_off, hi_off = 7 * w["baseline"][0], 7 * (w["persistence"][1] + 1) - 1
    lo, hi = data_span(measures)
    cand = np.arange(lo - lo_off, hi - hi_off + 1)
    if len(forb):
        a = cand[:, None] + lo_off
        b = cand[:, None] + hi_off
        cand = cand[~((forb[None, :, 0] <= b) & (forb[None, :, 1] >= a)).any(axis=1)]
    best: list[int] = []
    gap = hi_off - lo_off  # anchors closer than this would overlap
    for _ in range(w["placebo_draws"] if len(cand) else 0):
        blocked = np.zeros(hi - lo + 2 * gap + 2, dtype=bool)
        taken: list[int] = []
        for c in rng.permutation(cand):
            i = int(c) - lo + gap
            if not blocked[i]:
                taken.append(int(c))
                blocked[i - gap:i + gap + 1] = True
        if len(taken) > len(best):
            best = taken
    return [Unit(f"{case_id}-P{i:02d}", case_id, a, a) for i, a in enumerate(sorted(best))]
