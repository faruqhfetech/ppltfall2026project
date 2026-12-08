"""Write results/DATA_DICTIONARY.md from the derived panels."""

from __future__ import annotations

import re

import pandas as pd

from src.common import FINAL, INTERIM, ROOT, load_cases

RULES: list[tuple[str, str]] = [
    (r"^case_id$", "Case code (ISO 3166-1 alpha-2), see config/cases.toml"),
    (r"^group$", "Case group: collapse or near_miss_candidate (config/cases.toml)"),
    (r"^pathway$", "Collapse pathway assigned in config/cases.toml"),
    (r"^week$", "Week start (Sunday)"),
    (r"^date$", "Calendar day"),
    (r"^month$", "Month start"),
    (r"^year$", "Calendar year"),
    (r"^weeks_to_trigger$", "Weeks from the case's reference date (negative = before)"),
    (r"^n_days$", "Days of daily data in the week"),
    (r"^tor_relay$", "Tor Metrics: daily directly connecting users (weekly mean)"),
    (r"^tor_relay_frac$", "Tor Metrics: share of relays reporting (quality indicator)"),
    (r"^tor_bridge$", "Tor Metrics: daily bridge users (weekly mean)"),
    (r"^tor_bridge_fte$", "Tor Metrics: bridge users via the fte transport"),
    (r"^tor_bridge_(\w+)$", "Tor Metrics: bridge users via the {0} transport (midpoint of Tor Metrics' low/high range)"),
    (r"^tor_(relay|bridge)_per100k_net$", "Tor {0} users per 100,000 internet users (WDI-based, interpolated daily)"),
    (r"^internet_users$", "Internet users (people): WDI internet % x population, interpolated daily"),
    (r"^ioda_(\w+?)(_daymin)?$", "IODA {0} signal (weekly mean; _daymin = lowest day in the week)"),
    (r"^ooni_(\w+)_n$", "OONI: {0} measurements in the week"),
    (r"^ooni_(\w+)_anom$", "OONI: {0} measurements flagged anomalous"),
    (r"^ooni_(\w+)_anom_share$", "OONI: anomalous share of {0} measurements"),
    (r"^kio_any(_days)?$", "#KeepItOn: days with any listed disruption"),
    (r"^kio_ordered(_days)?$", "#KeepItOn: days with a state-ordered disruption"),
    (r"^kio_ordered_national(_days)?$", "#KeepItOn: days with a state-ordered national disruption"),
    (r"^kio_ordered_national_full(_days)?$", "#KeepItOn: days with a state-ordered national full-network shutdown"),
    (r"^gt_(\w+?)__(\w+)_sd$", "Google Trends {0} '{1}': SD across repeated pulls"),
    (r"^gt_fintopic__(\w+)$", "Google Trends topic '{0}' (language-independent; mean of repeated pulls, 0-100)"),
    (r"^gt_(\w+?)__(\w+)$", "Google Trends {0} search term '{1}' (mean of repeated pulls, 0-100)"),
    (r"^acled_fatalities$", "ACLED: reported fatalities in the week"),
    (r"^acled_(\w+)$", "ACLED: events of type '{0}' in the week (0 = none listed)"),
    (r"^fx_lcu_per_usd$", "Official exchange rate, local currency per USD (World Bank GEM, monthly)"),
    (r"^fx_parallel_lcu_per_usd$", "Parallel-market rate, local currency per USD (Lebanon only; World Bank Real-Time FX)"),
    (r"^fx_dep_12m$", "12-month depreciation: log change of the parallel rate where available, else the official rate"),
    (r"^reserves_usd_mn$", "Total reserves, USD millions (World Bank GEM, monthly)"),
    (r"^reserves_drop_12m$", "12-month fall in reserves (log change, positive = fall)"),
    (r"^fsi_total$", "Fragile States Index total score"),
    (r"^fsi_(\w+)$", "Fragile States Index sub-indicator {0}"),
    (r"^vdem_(\w+)$", "V-Dem v16: {0}"),
    (r"^unhcr_(\w+)$", "UNHCR: {0} originating from the country (all countries of asylum)"),
    (r"^wdi_internet_pct$", "WDI: individuals using the internet (% of population)"),
    (r"^wdi_population$", "WDI: total population"),
    (r"^excluded$", "Index: week set aside (national full shutdown or within its 30-day buffer)"),
    (r"^legacy$", "Index: days with a state-ordered restriction in the previous 26 weeks ([signals] legacy_weeks)"),
    (r"^z_(\w+)$", "Index: {0} standardized against the case's baseline year"),
    (r"^info_index$", "Communication exit index (mean of standardized communication measures)"),
    (r"^fin_index$", "Financial index (mean of standardized FX depreciation and crypto searches)"),
    (r"^bm_(\w+)$", "Benchmark series: {0}"),
]


def describe(col: str) -> str:
    for pat, text in RULES:
        m = re.match(pat, col)
        if m:
            return text.format(*[g or "" for g in m.groups()])
    return "(undocumented)"


def table(df: pd.DataFrame) -> list[str]:
    lines = ["| Column | Meaning | Type | Non-missing |", "|---|---|---|---|"]
    for c in df.columns:
        lines.append(f"| `{c}` | {describe(c)} | {df[c].dtype} | {df[c].notna().mean():.0%} |")
    return lines


def main() -> None:
    files = [("data/final/panel_country_week.parquet", "One row per case and week; main analysis grain."),
             ("data/final/panel_country_year.parquet", "One row per case and year; annual context."),
             ("data/final/signals.parquet", "Country exit indices and their standardized components (python run.py signals)."),
             (f"data/interim/{load_cases()[0].id}_daily.parquet", "Daily data per case (one file per case: <CASE>_daily.parquet).")]
    out = ["# Data dictionary", "",
           "Generated by `python run.py data-dictionary` from the derived files. These files are not included; "
           "`python run.py clean` (and `signals`) rebuild them from the raw data described in the README (Data).", ""]
    undocumented = []
    for rel, what in files:
        df = pd.read_parquet(ROOT / rel)
        out += [f"## `{rel}`", "", f"{what} {len(df):,} rows.", ""] + table(df) + [""]
        undocumented += [c for c in df.columns if describe(c) == "(undocumented)"]
    (ROOT / "results" / "DATA_DICTIONARY.md").write_text("\n".join(out), encoding="utf-8")
    print("-> results/DATA_DICTIONARY.md" + (f" (undocumented: {sorted(set(undocumented))})" if undocumented else ""))


if __name__ == "__main__":
    main()
