"""Change-point detection (dynamic programming, BIC) with block-bootstrap intervals."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import ruptures as rpt


@dataclass
class BreakResult:
    n: int
    k: int                                   # number of breaks chosen
    breaks: list = field(default_factory=list)   # break labels (first week of each new segment)
    means: list = field(default_factory=list)    # segment means
    first_up: float | None = None            # label of the first upward break
    size: float | None = None                # mean shift at first_up (in series units)
    ci: tuple = (None, None)                 # bootstrap interval for first_up
    boot: np.ndarray | None = None           # bootstrap draws of first_up (NaN = none found)
    present_share: float | None = None       # share of bootstrap draws with an upward break


def _segments(y: np.ndarray, bkps: list[int]) -> tuple[list[float], np.ndarray]:
    edges = [0] + list(bkps)
    means, fitted = [], np.empty_like(y)
    for a, b in zip(edges[:-1], edges[1:]):
        m = y[a:b].mean()
        means.append(m)
        fitted[a:b] = m
    return means, fitted


def _bic(y: np.ndarray, bkps: list[int]) -> float:
    n = len(y)
    _, fitted = _segments(y, bkps)
    rss = max(((y - fitted) ** 2).sum(), 1e-12)
    k = len(bkps) - 1
    return n * np.log(rss / n) + (2 * k + 1) * np.log(n)


def segment(y: np.ndarray, method: str, max_breaks: int, min_size: int) -> list[int]:
    """Return ruptures-style breakpoints (end indices, last = n)."""
    n = len(y)
    if n < 2 * min_size:
        return [n]
    if method == "pelt":
        pen = 2 * np.log(n) * np.var(y) if np.var(y) > 0 else 1.0
        bkps = rpt.Pelt(model="l2", min_size=min_size, jump=1).fit(y).predict(pen=pen)
        if len(bkps) - 1 <= max_breaks:
            return bkps
        # too many breaks: best segmentation with exactly max_breaks
        return rpt.Dynp(model="l2", min_size=min_size, jump=1).fit(y).predict(n_bkps=max_breaks)
    algo = rpt.Dynp(model="l2", min_size=min_size, jump=1).fit(y)
    best, best_bic = [n], _bic(y, [n])
    for k in range(1, max_breaks + 1):
        if n < (k + 1) * min_size:
            break
        b = algo.predict(n_bkps=k)
        s = _bic(y, b)
        if s < best_bic:
            best, best_bic = b, s
    return best


def _first_up(y: np.ndarray, bkps: list[int]) -> tuple[int | None, float | None]:
    means, _ = _segments(y, bkps)
    for i, b in enumerate(bkps[:-1]):
        if means[i + 1] > means[i]:
            return b, means[i + 1] - means[i]
    return None, None


def _block_bootstrap(resid: np.ndarray, block: int, rng: np.random.Generator) -> np.ndarray:
    n = len(resid)
    starts = rng.integers(0, max(n - block, 1), size=int(np.ceil(n / block)))
    return np.concatenate([resid[s:s + block] for s in starts])[:n]


def detect(series: pd.Series, cfg: dict, bootstrap: bool = True) -> BreakResult:
    """series: values indexed by a time label (e.g. weeks_to_trigger). NaNs are dropped."""
    s = series.dropna()
    b = cfg["breaks"]
    y, labels = s.to_numpy(dtype=float), s.index.to_numpy()
    n = len(y)
    if n < 2 * b["min_size"]:
        return BreakResult(n=n, k=0)
    bkps = segment(y, b["method"], b["max_breaks"], b["min_size"])
    means, fitted = _segments(y, bkps)
    up, size = _first_up(y, bkps)
    res = BreakResult(n=n, k=len(bkps) - 1, breaks=[labels[i] for i in bkps[:-1]], means=means,
                      first_up=labels[up] if up is not None else None, size=size)
    if not bootstrap:
        return res
    rng = np.random.default_rng(b["seed"])
    resid = y - fitted
    draws = np.full(b["bootstrap"], np.nan)
    for r in range(b["bootstrap"]):
        yb = fitted + _block_bootstrap(resid, b["block"], rng)
        u, _ = _first_up(yb, segment(yb, b["method"], b["max_breaks"], b["min_size"]))
        if u is not None:
            draws[r] = labels[u]
    res.boot = draws
    res.present_share = float(np.isfinite(draws).mean())
    if np.isfinite(draws).any():
        a = (1 - b["ci"]) / 2
        res.ci = tuple(np.nanquantile(draws, [a, 1 - a]))
    return res
