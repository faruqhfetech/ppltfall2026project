"""Event file validation, event-set filters, windows, placebo packing, resampling."""

import numpy as np
import pandas as pd
import pytest

from src.events import load, placebo, simulate, tests as T, windows
from src.events.measures import Measure, day


def _ev(**kw):
    base = dict(event_uid="AA-C-2021-01-01", case_id="AA", domain="communication", source_type="restriction",
                subtype="platform", scope="national", start="2021-01-01", start_precision="exact", end="",
                predictability="sudden", verified="yes", evidence_url="", evidence_quote="", note="")
    base.update(kw)
    return base


def test_validate_rejects_unknown_codes():
    with pytest.raises(ValueError):
        load.validate(pd.DataFrame([_ev(source_type="government")]))


def test_validate_accepts_blank_codes_and_parses_dates():
    ev = load.validate(pd.DataFrame([_ev(scope="")]))
    assert ev["start"].iloc[0] == pd.Timestamp("2021-01-01") and pd.isna(ev["end"].iloc[0])


def test_validate_rejects_duplicate_ids():
    with pytest.raises(ValueError):
        load.validate(pd.DataFrame([_ev(), _ev()]))


def test_event_set_filters(cfg):
    for name, ok in simulate.check_filters(cfg):
        assert ok, name


def test_window_mean_daily_and_weekly():
    d = Measure("tor_relay", "communication", "day", 0, np.arange(100, dtype=float))
    assert windows.window_mean(d, 14, [0, 0], 0.5) == pytest.approx(np.mean(np.arange(14, 21)))
    w = Measure("gt_x", "communication", "week", day("2021-01-03"), np.arange(10, dtype=float))
    assert windows.window_mean(w, day("2021-01-20"), [0, 1], 0.5) == pytest.approx(2.5)


def test_window_mean_coverage_rule():
    v = np.full(14, np.nan)
    v[0] = 1.0
    assert np.isnan(windows.window_mean(Measure("t", "communication", "day", 0, v), 0, [0, 1], 0.5))


def test_placebo_windows_do_not_overlap_each_other_or_events(cfg):
    rng = np.random.default_rng(0)
    m = {"tor_relay": Measure("tor_relay", "communication", "day", 18000, np.ones(3000))}
    forb = np.array([[18800, 19000]])
    units = placebo.sample("AA", m, forb, cfg, rng)
    assert len(units) >= 3
    spans = sorted(windows.span(u, cfg) for u in units)
    for (_, a1), (b0, _) in zip(spans, spans[1:]):
        assert a1 < b0
    for lo, hi in spans:
        assert not windows.overlaps(lo, hi, forb)


def test_permutation_null_is_centred():
    rng = np.random.default_rng(1)
    case = np.repeat(["A", "B", "C"], 20)
    x = rng.normal(size=60)
    lab = np.tile(np.r_[np.ones(5, bool), np.zeros(15, bool)], 3)
    null = T.perm_null(case, x, lab, 4000, rng)
    assert abs(null.mean()) < 0.05


def test_cluster_bootstrap_shape():
    rng = np.random.default_rng(2)
    out = T.cluster_boot(np.array(["A", "A", "B"]), np.ones((3, 2)), 50, rng)
    assert out.shape == (50, 2)
