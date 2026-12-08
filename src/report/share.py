"""Processed data for release: data/shared/*.csv, with ACLED removed (its terms forbid redistribution)."""
from __future__ import annotations

import pandas as pd

from src.common import FINAL, ROOT

INTERIM = ROOT / "data" / "interim"
OUT = ROOT / "data" / "shared"


def _drop_acled(df: pd.DataFrame) -> pd.DataFrame:
    return df[[c for c in df.columns if "acled" not in c.lower()]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {
        "panel_country_week": pd.read_parquet(FINAL / "panel_country_week.parquet"),
        "panel_country_year": pd.read_parquet(FINAL / "panel_country_year.parquet"),
        "signals": pd.read_parquet(FINAL / "signals.parquet"),
        "panel_country_day": pd.concat([pd.read_parquet(f) for f in sorted(INTERIM.glob("*_daily.parquet"))],
                                       ignore_index=True),
        "signal_components_used": pd.read_csv(FINAL / "signal_components_used.csv"),
        "keepiton_events_coded": pd.read_csv(INTERIM / "keepiton_events_draft.csv"),
    }
    q = pd.read_csv(FINAL / "quality_report.csv", index_col=0)
    tables["quality_report"] = q[~q.index.astype(str).str.contains("acled", case=False)].reset_index()
    for name, df in tables.items():
        df = _drop_acled(df)
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name}: {len(df)} rows -> data/shared/{name}.csv")
