# Privacy as Continuity Infrastructure

**Circumvention and currency exit under institutional disruption.** Faruq (Umar) Hammed and Muhammad Kamil Idris, Carnegie Mellon University Africa (19-608 Privacy, Policy, Law and Technology, Fall 2026).

We ask what happens to public demand for coping tools when a country's communication or financial systems are disrupted. Communication disruptions are internet shutdowns and platform blocks. Financial disruptions are devaluations, currency floats, bank closures, and debt defaults.

The study uses only public, country-level data for nine countries: Sri Lanka, Lebanon, Sudan, Ethiopia, Myanmar, Pakistan, Egypt, Nigeria, and Kenya. We dated and verified 68 disruption events against sources we opened, then measured Tor use and Google search demand in the weeks around each event, comparing them with quiet periods in the same country (placebo windows). We ask whether demand rises after a disruption (RQ1), rises before predictable ones (RQ2), lasts (RQ3), and differs between state-imposed restrictions and institutional failures (RQ4).

**Main findings:**
- **RQ1.** After internet shutdowns and platform blocks, searches for VPNs and proxies more than doubled, while measured Tor use barely changed. Searches for cryptocurrency did not rise after financial disruptions.
- **RQ2–RQ4.** Demand did not rise more before predictable disruptions than before sudden ones. Persistence on the combined index, and the restriction-versus-failure comparison, were inconclusive; in our data almost every restriction is a communication event and almost every failure a financial one.
- **Extended measures.** After financial disruptions, searches for the US dollar and the exchange rate rose and stayed up for about six months, and rose with monthly currency depreciation; Bitcoin searches did not. VPN searches stayed elevated for months after communication disruptions. Each kind of disruption was followed by its own kind of search.

The full report is [paper/pplt_f26_final_report.pdf](paper/pplt_f26_final_report.pdf). Every reported number, and the file and row it comes from, is listed in [results/NUMBERS.md](results/NUMBERS.md).

## Quick start

Requires Python 3.14 (the versions we used are pinned in `requirements.txt`).

```bash
python -m pip install -r requirements.txt
```

```bash
python -m pytest -q tests
```

The tests need no data. The processed data in `data/shared/` can be explored directly. To rebuild every result from scratch, you need the raw data, which is not included; obtain it as described under [Data](#data), then run:

```bash
python run.py verify-data
```

```bash
python run.py reproduce
```

`reproduce` runs, in order:
- cleaning and the country exit indices;
- the event analysis;
- the extended measures;
- the numbers registry; and
- the shared data export (`data/shared/`).

Add `--simulations` to rerun the simulation study, which is slow. `python run.py --help` lists every step.

## How the work is organized

| Path | Contents |
|---|---|
| `run.py` | The only entry point; one command per pipeline step |
| `config/` | Cases and reference dates, search terms and topics, and every analysis setting (`analysis.toml`) |
| `src/acquire/` | One downloader per source |
| `src/clean/` | Raw data to daily and weekly panels |
| `src/events/` | Event analysis: event sets, windows, placebo windows, tests, and simulation |
| `src/indices/` | Country exit indices and change-point detection (used by the financial diagnostics) |
| `src/explore/` | Extended measures: week-by-week profiles, placebo tests, currency-pressure analysis, and diagnostics |
| `src/report/` | Numbers registry, data dictionary, and the shared data export |
| `src/config.py`, `src/common.py` | Settings loader; paths, cases and data checksums |
| `coding/` | Event coding: `events_final.csv` (the analyzed events) and `verify/` (per-batch events and evidence) |
| `data/` | `manifest.csv` (source and checksum of every raw file) and `shared/` (processed data without ACLED) |
| `docs/` | `PROTOCOL.md`: the rules every coded event follows |
| `paper/` | The final report |
| `results/` | All outputs, by stage: `events/`, `explore/`, and `simulations/`, plus `NUMBERS.md` and `DATA_DICTIONARY.md` |
| `tests/` | Data-free tests |
| `LICENSE` | MIT license for the code (`coding/LICENSE`: CC BY 4.0 for the event data) |

## How to read the results

1. **The main tests** (RQ1–RQ4 and the 18 robustness specifications) are in `results/events/`.
2. **The extended measures** (cross-country-adjusted searches, the language-independent "US dollar," "exchange rate," "gold," and "Bitcoin" topics, the 12–26 week window, depreciation, and peer-to-peer bitcoin markets) are in `results/explore/`.

## Data

**Processed data is included** in `data/shared/` as CSV files: the weekly, daily, and yearly country panels, the country indices, the coded #KeepItOn events, and the data quality report. ACLED columns are removed, since ACLED's terms do not allow its data to be redistributed. `python run.py share` rebuilds these files from the full pipeline. Column meanings are in [results/DATA_DICTIONARY.md](results/DATA_DICTIONARY.md). Please credit the original providers listed below, including the Tor Project, Google Trends, Access Now (#KeepItOn), IODA, OONI, the World Bank, UNHCR, the Fund for Peace (Fragile States Index), and V-Dem.

**Raw data is not included.** `data/manifest.csv` records every raw file we used: its path, source, exact query or URL, download time, and SHA-256 checksum. After obtaining the data, `python run.py verify-data` lists any file that is missing or differs from ours.

Most sources download with `python run.py data <SOURCE>`; `python run.py cases` lists each country's window. Four need a browser or an account. Save each into `data/raw/<folder>/` and record it with `python run.py manifest <file> <source> "<where it came from>"`.

| Source | Folder | How to obtain | Used for |
|---|---|---|---|
| Tor Metrics | `tor/`, `tor_full/` | `run.py data tor tor_full` | Daily Tor users |
| Google Trends (terms and topics) | `gtrends/` | `run.py data gtrends gtrends_chain gtrends_topics` | Weekly search demand |
| Access Now #KeepItOn | `keepiton/` | **Manual:** the public #KeepItOn STOP Google Sheet, File → Download → .xlsx (keeps every year's tab) | Candidate shutdown and block events |
| ACLED | `acled/` | **Manual:** register at acleddata.com and export all event types for the ten case countries, 2016-01-01 to 2025-09-30 | Conflict and protest benchmarks |
| V-Dem v16 | `vdem/` | **Manual:** v-dem.net/data, Country-Year: V-Dem Full+Others (CSV) | Capacity and democracy context |
| World Bank Real-Time FX, Lebanon | `fx_parallel/` | **Manual:** microdata.worldbank.org/catalog/6147, Lebanon market files, unzipped | Lebanon's parallel exchange rate |
| Fragile States Index | `fsi/` | `run.py data fsi` (2006–2023); 2024 from data.mendeley.com/datasets/bhbcjtgjdm/1 | Fragility benchmark |
| IODA, OONI | `ioda/`, `ooni/` | `run.py data ioda ooni` | Outage dates; when tools were blocked |
| World Bank WDI and Global Economic Monitor | `worldbank/`, `macro/` | `run.py data worldbank macro` | Internet use; exchange rates and reserves |
| UNHCR | `unhcr/` | `run.py data unhcr` | Displacement benchmark |
| UsefulTulips (LocalBitcoins, Paxful) | `p2p/` | `run.py data p2p` | Peer-to-peer bitcoin trading, to August 2022 |

**Google Trends cannot be re-downloaded exactly.** Google returns a fresh sample for every request, so a new pull differs slightly from ours, although averaging three pulls per term reduces the noise. Exact reproduction needs our original pulls; contact the authors.

## Principles

1. Everything is scripted. Raw data is never edited by hand, and every downloaded file has a checksum in `data/manifest.csv`.
2. Every event field is supported by a source we opened and quoted, or it is marked as not established ([docs/PROTOCOL.md](docs/PROTOCOL.md)).
3. Aggregate, country-level data only. No individuals are observed or recruited.

## License and data terms

The code is released under the MIT License (see [LICENSE](LICENSE)). The event dataset and evidence in `coding/` are released under CC BY 4.0 (see [coding/LICENSE](coding/LICENSE)). Each data provider's terms apply. No raw data is redistributed, and the processed data in `data/shared/` excludes ACLED, whose terms do not allow its data to be shared. The event records in `coding/` include fields from Access Now's #KeepItOn dataset, credited to Access Now.
