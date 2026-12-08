"""Build the daily, weekly and annual panels and the quality report."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.clean import sources as S
from src.common import FINAL, INTERIM, ROOT, Case, load_cases


def _internet_users_daily(case: Case, ann: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.Series:
    """Internet users (people), interpolated daily from annual WDI values placed at mid-year."""
    a = ann[ann["case_id"] == case.id].dropna(subset=["wdi_internet_pct", "wdi_population"])
    s = pd.Series((a["wdi_internet_pct"] / 100 * a["wdi_population"]).values,
                  index=pd.to_datetime(a["year"].astype(str) + "-07-01"))
    s = s.reindex(s.index.union(dates)).interpolate(method="time").ffill().bfill()
    return s.reindex(dates)


def build_case(case: Case, ann: pd.DataFrame, events: pd.DataFrame,
               acled: pd.DataFrame, macro: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    days = pd.date_range(case.start, case.end, freq="D")
    daily = pd.DataFrame({"date": days})
    for part in [S.tor_daily(case), S.ioda_daily(case), S.ooni_daily(case), S.keepiton_daily(case, events)]:
        if len(part):
            daily = daily.merge(part, on="date", how="left")
    net = _internet_users_daily(case, ann, days).values
    daily["internet_users"] = net
    for col in ["tor_relay", "tor_bridge"]:
        daily[f"{col}_per100k_net"] = daily[col] / net * 1e5
    daily.insert(0, "case_id", case.id)

    # daily -> weekly
    daily["week"] = S.week_start(daily["date"])
    mean_cols = [c for c in daily.columns if c.startswith(("tor_", "ioda_")) or c == "internet_users"]
    sum_cols = [c for c in daily.columns if c.startswith(("ooni_", "kio_"))]
    g = daily.groupby("week")
    weekly = g[mean_cols].mean().join(g[sum_cols].sum(min_count=1))
    ioda_cols = [c for c in daily.columns if c.startswith("ioda_")]
    weekly = weekly.join(g[ioda_cols].min().add_suffix("_daymin"))
    weekly = weekly.join(g["date"].count().rename("n_days"))
    weekly.columns = [c if not c.startswith("kio_") else c + "_days" for c in weekly.columns]
    for t in ["tor", "psiphon", "web_connectivity"]:
        if f"ooni_{t}_n" in weekly:
            weekly[f"ooni_{t}_anom_share"] = weekly[f"ooni_{t}_anom"] / weekly[f"ooni_{t}_n"].replace(0, np.nan)
    weekly = weekly.reset_index()

    # weekly sources
    gt = S.gtrends_weekly(case)
    if len(gt):
        weekly = weekly.merge(gt, on="week", how="left")
    weekly = weekly.merge(acled[acled["case_id"] == case.id].drop(columns="case_id"), on="week", how="left")
    acled_cols = [c for c in weekly.columns if c.startswith("acled_")]
    weekly[acled_cols] = weekly[acled_cols].fillna(0)  # ACLED lists events; no row = no event

    # monthly and annual context
    weekly["month"] = weekly["week"].dt.to_period("M").dt.to_timestamp()
    weekly["year"] = weekly["week"].dt.year
    weekly = weekly.merge(macro[macro["case_id"] == case.id].drop(columns="case_id"), on="month", how="left")
    weekly = weekly.merge(ann[ann["case_id"] == case.id].drop(columns="case_id"), on="year", how="left")

    trig = pd.Timestamp(case.trigger)
    weekly.insert(0, "case_id", case.id)
    weekly.insert(1, "group", case.group)
    weekly.insert(2, "pathway", case.pathway)
    weekly["weeks_to_trigger"] = ((weekly["week"] - S.week_start(pd.Series([trig])).iloc[0]).dt.days // 7)
    return daily, weekly


def quality(panel: pd.DataFrame) -> pd.DataFrame:
    """Share of non-missing weeks per column and case (ACLED zero-filled, so always 1)."""
    skip = {"case_id", "group", "pathway", "week", "month", "year", "weeks_to_trigger", "n_days"}
    cols = [c for c in panel.columns if c not in skip and not c.endswith("_sd")]
    return panel.groupby("case_id")[cols].apply(lambda d: d.notna().mean()).T.round(2)


def main() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    FINAL.mkdir(parents=True, exist_ok=True)
    ann = S.annual()
    events = S.keepiton_events()
    acled = S.acled_weekly()
    macro = S.macro_monthly()
    events.to_csv(INTERIM / "keepiton_events_draft.csv", index=False)

    weeks = []
    for case in load_cases():
        daily, weekly = build_case(case, ann, events, acled, macro)
        daily.to_parquet(INTERIM / f"{case.id}_daily.parquet", index=False)
        weeks.append(weekly)
    panel = pd.concat(weeks, ignore_index=True)
    panel.to_parquet(FINAL / "panel_country_week.parquet", index=False)
    ann.to_parquet(FINAL / "panel_country_year.parquet", index=False)

    q = quality(panel)
    q.to_csv(FINAL / "quality_report.csv")
    header = "| column | " + " | ".join(q.columns) + " |\n|---|" + "---|" * len(q.columns) + "\n"
    rows = "".join(f"| {i} | " + " | ".join(f"{v:.2f}" for v in r) + " |\n" for i, r in q.iterrows())
    (FINAL / "quality_report.md").write_text(
        "# Data-quality report\n\nShare of weeks with data, per column and case.\n\n" + header + rows,
        encoding="utf-8")
    print(f"-> data/final/ ({panel.shape[0]} case-weeks)")


if __name__ == "__main__":
    main()
