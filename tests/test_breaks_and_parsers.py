"""Change-point detection, the P2P page parser, profile baselining, CLI."""

import subprocess
import sys

import numpy as np
import pandas as pd

from src.acquire.p2p_tulips import parse
from src.indices.breaks import segment
from src.events.measures import week_of
from src.explore.event_profiles import K, PRE, profile

from conftest import ROOT


def test_segment_finds_single_step():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(60), np.full(60, 3.0)] + rng.normal(0, 0.3, 120)
    b = segment(y, "dynp", 3, 8)
    assert any(abs(x - 60) <= 2 for x in b[:-1])


def test_segment_no_break_in_noise():
    rng = np.random.default_rng(1)
    assert segment(rng.normal(size=120), "dynp", 3, 8) == [120]


def test_p2p_parser_keeps_traces_apart():
    html = ('x Plotly.newPlot(\'id1\', [{"name": "USD Equivalent Volume", "x": ["2020-01-01"], "y": [5]},'
            '{"name": "USD Equivalent Volume", "x": ["2020-01-31"], "y": [9]}], {}) y')
    d = parse(html)
    assert d["trace_no"].tolist() == [0, 1] and d["value"].tolist() == [5, 9]


def test_profile_is_baselined_on_pre_period():
    start = 20000
    w0 = week_of(start)
    idx = w0 + 7 * np.arange(-40, 40)
    s = pd.Series(np.where(idx >= w0, 2.0, 1.0), index=idx)
    p = profile(s, start)
    assert np.allclose(p[PRE], 0) and np.allclose(p[K >= 0], 1.0)


def test_cli_help():
    r = subprocess.run([sys.executable, "run.py", "--help"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0 and "reproduce" in r.stdout
