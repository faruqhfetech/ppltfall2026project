"""Single entry point for the whole project (make is not assumed to be installed).

Rebuild everything from raw data (after obtaining it, see README.md, Data):
    python run.py verify-data                  # check raw files against data/manifest.csv
    python run.py reproduce [--simulations]    # every step below, in order

Data
    python run.py cases                        # list cases and windows
    python run.py data [SOURCE ...] [--case ID ...] [--overwrite]
        # SOURCE: tor tor_full ioda ooni worldbank macro unhcr fsi gtrends gtrends_chain gtrends_topics p2p
    python run.py manifest FILE SOURCE QUERY   # record a manually downloaded file
    python run.py clean                        # weekly/annual panels + quality report

Event analysis (plan frozen on 2026-10-16, before results)
    python run.py signals                      # country exit indices -> data/final/signals.parquet (used by explore)
    python run.py events-merge                 # audited verification batches -> coding/events_final.csv
    python run.py events-simulate [--n 200] [--real-counts] [--tor-full]
    python run.py events-run                   # Q1-Q4 -> results/events/
    python run.py events-robustness            # robustness variants (windows, seasonality, measures, dates, countries)

Exploratory analysis (labelled exploratory; results/explore/)
    python run.py explore                      # profiles, placebo tests, FX exposure, tables, diagnostics

Reporting
    python run.py numbers                      # results/NUMBERS.md: every reported number and its source file
    python run.py data-dictionary              # results/DATA_DICTIONARY.md from the derived panels
    python run.py share                        # processed data without ACLED -> data/shared/
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.common import FINAL, ROOT, load_cases, record

SOURCES = ["tor", "tor_full", "ioda", "ooni", "worldbank", "macro", "unhcr", "fsi", "gtrends", "gtrends_chain",
           "gtrends_topics", "p2p"]
RESULTS = ROOT / "results"
SIMS = RESULTS / "simulations"


def cmd_cases(_args) -> None:
    for c in load_cases():
        print(f"{c.id:3} {c.group:20} {c.pathway:15} trigger={c.trigger}  window={c.start}..{c.end}")


def cmd_data(args) -> None:
    from src.acquire import fsi, gtrends, gtrends_topics, ioda, macro, ooni, p2p_tulips, tor, unhcr, worldbank

    cases = load_cases()
    if args.case:
        cases = [c for c in cases if c.id in args.case]
    sources = args.sources or SOURCES
    unknown = set(sources) - set(SOURCES)
    if unknown:
        raise SystemExit(f"unknown source(s): {', '.join(sorted(unknown))}; choose from {SOURCES}")
    codes = [c.iso2 for c in cases]
    # sources fetched once for all countries
    once = {"worldbank": lambda: worldbank.fetch(codes, args.overwrite),
            "macro": lambda: macro.fetch(codes, args.overwrite),
            "unhcr": lambda: unhcr.fetch(codes, args.overwrite),
            "fsi": lambda: fsi.fetch(args.overwrite),
            "p2p": p2p_tulips.main}
    # sources fetched per case window
    per_case = {"tor": tor.fetch, "tor_full": tor.fetch_full, "ioda": ioda.fetch, "ooni": ooni.fetch,
                "gtrends": gtrends.fetch}
    for s in sources:
        if s in once:
            print(f"[{s}]")
            once[s]()
    if "tor" in sources:
        tor.fetch_global(overwrite=args.overwrite)
    if "gtrends_chain" in sources:  # needs the cleaned panel (baseline medians)
        from src.acquire import gtrends_chain
        from src import config as C
        print("[gtrends_chain]")
        gtrends_chain.fetch(C.load(), args.overwrite)
    if "gtrends_topics" in sources:
        print("[gtrends_topics]")
        gtrends_topics.main([c.id for c in cases])
    for c in cases:
        for s in sources:
            if s in per_case:
                print(f"[{s}] {c.id} {c.start}..{c.end}")
                per_case[s](c, overwrite=args.overwrite)


def cmd_clean(_args) -> None:
    from src.clean import panel
    panel.main()


def cmd_signals(args) -> None:
    from src import config as C
    from src.indices import signals as build

    cfg = C.load()
    C.require_memo(cfg, args.force)
    build.main(cfg)


def _require_frozen(cfg: dict) -> None:
    if not cfg["events"].get("plan_frozen"):
        raise SystemExit("Refusing to run on real data: the event analysis plan is not frozen.\n"
                         "Freeze and tag the plan, then set plan_frozen = true in [events] of "
                         "config/analysis.toml.\n(To test the code, use: python run.py events-simulate)")


def cmd_events_simulate(args) -> None:
    from src import config as C
    from src.events import simulate

    cfg = C.load({"events.bootstrap": args.bootstrap, "events.permutations": args.permutations})
    report = simulate.main(cfg, args.n, real_counts=args.real_counts, tor_full=args.tor_full)
    out = SIMS / ("events" + ("_real_counts" if args.real_counts else "")
                     + ("_tor_full" if args.tor_full else ""))
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(report, encoding="utf-8")
    print(f"-> {out.relative_to(ROOT)}/report.md")


def cmd_events_run(_args) -> None:
    from src import config as C
    from src.events import load, measures, pipeline

    cfg = C.load()
    _require_frozen(cfg)
    ev = load.read(cfg=cfg)
    sets = load.split(ev, cfg)
    ms = measures.load_real(cfg, ev)
    out = RESULTS / "events"
    out.mkdir(parents=True, exist_ok=True)
    for label, analysed, q4 in [("main", sets["q13"], sets["q4"]), ("robust_all_verified", sets["robust"], None)]:
        res = pipeline.analyze(ms, ev, analysed, cfg, q4=q4)
        for name, tab in res.items():
            tab.to_csv(out / f"{label}_{name}.csv", index=False)
    print("events -> results/events/")


def cmd_events_robustness(_args) -> None:
    from src import config as C
    from src.events import load, measures, robustness

    cfg = C.load()
    _require_frozen(cfg)
    ev = load.read(cfg=cfg)
    out = RESULTS / "events"
    out.mkdir(parents=True, exist_ok=True)
    tab = robustness.run(measures.load_real(cfg, ev), ev, cfg)
    tab.to_csv(out / "robustness.csv", index=False)
    print("robustness -> results/events/robustness.csv")


def cmd_events_merge(_args) -> None:
    from src.events import merge_verified

    ev = merge_verified.main()
    print(f"{len(ev)} events -> coding/events_final.csv")


def cmd_explore(_args) -> None:
    from src.explore import event_profiles, event_tables, financial_diagnostics, fx_exposure, profile_tests

    for name, mod in [("event profiles", event_profiles), ("placebo tests", profile_tests),
                      ("per-event tables", event_tables), ("financial diagnostics", financial_diagnostics),
                      ("FX exposure", fx_exposure)]:
        print(f"[{name}]", flush=True)
        mod.main()


def cmd_numbers(_args) -> None:
    from src.report import numbers

    numbers.main()


def cmd_data_dictionary(_args) -> None:
    from src.report import data_dictionary

    data_dictionary.main()


def cmd_share(_args) -> None:
    from src.report import share

    share.main()


def cmd_verify_data(_args) -> None:
    from src.common import verify_manifest

    bad = verify_manifest()
    if bad:
        raise SystemExit(chr(10).join(bad))
    print("raw data matches data/manifest.csv")


def cmd_reproduce(args) -> None:
    """Every analysis step from raw data, in dependency order."""
    steps = [("clean", cmd_clean), ("signals", cmd_signals), ("events-merge", cmd_events_merge),
             ("events-run", cmd_events_run), ("events-robustness", cmd_events_robustness),
             ("explore", cmd_explore), ("numbers", cmd_numbers), ("share", cmd_share)]
    if args.simulations:
        sim = argparse.Namespace(n=100, bootstrap=400, permutations=1000, real_counts=True, tor_full=True)
        steps.insert(0, ("events-simulate", lambda _a: cmd_events_simulate(sim)))
    args.force = False
    for name, fn in steps:
        print(f"[{name}]", flush=True)
        fn(args)


def cmd_manifest(args) -> None:
    record((ROOT / args.file).resolve(), args.source, args.query)
    print("recorded", args.file)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cases").set_defaults(func=cmd_cases)
    d = sub.add_parser("data")
    d.add_argument("sources", nargs="*", help=" ".join(SOURCES))
    d.add_argument("--case", nargs="*")
    d.add_argument("--overwrite", action="store_true")
    d.set_defaults(func=cmd_data)
    sub.add_parser("clean").set_defaults(func=cmd_clean)
    s = sub.add_parser("signals")
    s.add_argument("--force", action="store_true", help="bypass the memo guard (not recommended)")
    s.set_defaults(func=cmd_signals)
    e = sub.add_parser("events-simulate")
    e.add_argument("--n", type=int, default=200, help="simulated datasets per scenario")
    e.add_argument("--bootstrap", type=int, default=400)
    e.add_argument("--permutations", type=int, default=1000)
    e.add_argument("--real-counts", action="store_true", help="main-set sizes of the real event file")
    e.add_argument("--tor-full", action="store_true", help="10-year Tor history")
    e.set_defaults(func=cmd_events_simulate)
    sub.add_parser("events-merge").set_defaults(func=cmd_events_merge)
    sub.add_parser("events-run").set_defaults(func=cmd_events_run)
    sub.add_parser("events-robustness").set_defaults(func=cmd_events_robustness)
    sub.add_parser("explore").set_defaults(func=cmd_explore)
    sub.add_parser("numbers").set_defaults(func=cmd_numbers)
    sub.add_parser("verify-data").set_defaults(func=cmd_verify_data)
    sub.add_parser("data-dictionary").set_defaults(func=cmd_data_dictionary)
    sub.add_parser("share").set_defaults(func=cmd_share)
    r = sub.add_parser("reproduce")
    r.add_argument("--simulations", action="store_true", help="also rerun the simulation study (slow)")
    r.set_defaults(func=cmd_reproduce)
    m = sub.add_parser("manifest")
    m.add_argument("file", type=Path)
    m.add_argument("source")
    m.add_argument("query")
    m.set_defaults(func=cmd_manifest)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
