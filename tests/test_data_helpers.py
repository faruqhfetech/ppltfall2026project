"""Date helpers, the #KeepItOn national-scope rule, measure construction."""

import numpy as np
import pandas as pd
import pytest

from src.clean.sources import NATIONAL_RE, week_start
from src.events.measures import day, from_series, mask_shutdowns, week_of


def test_week_start_is_sunday():
    d = pd.Series(pd.to_datetime(["2023-05-09", "2023-05-07", "2023-05-13"]))
    w = week_start(d)
    assert (w.dt.weekday == 6).all()
    assert w.tolist() == [pd.Timestamp("2023-05-07")] * 3


def test_week_of_matches_week_start():
    for s in ["2019-10-17", "2021-02-01", "2024-02-29", "2022-01-02"]:
        assert week_of(day(s)) == day(week_start(pd.Series([pd.Timestamp(s)])).iloc[0])


@pytest.mark.parametrize("label,national", [
    ("Nationwide", True), ("Entire country", True), ("Countrywide", True), ("country-wide", True),
    ("nationwde", True), ("All regions", True), ("Khartoum", False), ("Tigray region", False), ("", False)])
def test_national_scope_rule(label, national):
    assert bool(pd.Series([label.lower()]).str.contains(NATIONAL_RE, regex=True).iloc[0]) is national


def test_from_series_dense_daily_and_weekly():
    s = pd.Series([1.0, 2.0, 4.0], index=pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-04"]))
    m = from_series("tor_relay", s, "day")
    assert m.origin == day("2020-01-01") and len(m.values) == 4 and np.isnan(m.values[2])
    w = from_series("gt_crypto__Bitcoin", pd.Series([1.0, 3.0], index=pd.to_datetime(["2020-01-05", "2020-01-19"])),
                    "week")
    assert w.domain == "financial" and len(w.values) == 3 and np.isnan(w.values[1])


def test_mask_shutdowns_sets_days_missing_daily_only():
    s = pd.Series(np.ones(10), index=pd.date_range("2021-01-01", periods=10))
    m = mask_shutdowns(from_series("tor_relay", s, "day"), [(day("2021-01-03"), day("2021-01-05"))])
    assert np.isnan(m.values[2:5]).all() and np.isfinite(m.values[[0, 1, 5]]).all()
    w = from_series("gt_circumvention__VPN", pd.Series([1.0], index=pd.to_datetime(["2021-01-03"])), "week")
    assert mask_shutdowns(w, [(day("2021-01-03"), day("2021-01-05"))]) is w
