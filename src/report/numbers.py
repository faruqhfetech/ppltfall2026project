"""Registry of reported numbers and their source files -> results/NUMBERS.md."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from src.common import ROOT

R = ROOT / "results"


@dataclass
class Num:
    id: str
    section: str
    label: str
    file: str              # relative to results/
    where: str             # the row(s) read, in words
    command: str
    get: Callable[[], object]


def _csv(path: str) -> pd.DataFrame:
    return pd.read_csv(R / path)


def _row(path: str, **eq) -> pd.Series:
    d = _csv(path)
    for k, v in eq.items():
        d = d[d[k] == v]
    if len(d) != 1:
        raise ValueError(f"{path} {eq}: {len(d)} rows")
    return d.iloc[0]


def _fmt(x) -> str:
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        if not np.isfinite(x):
            return "n/a"
        if float(x).is_integer() and abs(x) >= 1:
            return str(int(x))
        return f"{x:.3f}" if abs(x) < 10 else f"{x:.1f}"
    if isinstance(x, tuple):
        return "[" + ", ".join(_fmt(v) for v in x) + "]"
    return str(x)


def _ci(r: pd.Series, lo="ci_lo", hi="ci_hi") -> tuple:
    return (r[lo], r[hi])


def registry() -> list[Num]:
    E, X = "events-run", "explore"
    q1 = "events/main_q1.csv"
    n: list[Num] = []

    # Event analysis, frozen plan
    def q1row(group, measure="index", window="response"):
        return lambda: _row(q1, group=group, measure=measure, window=window)
    for g in ["all", "communication", "financial", "restriction", "failure"]:
        n.append(Num(f"ev_q1_{g}_est", "Event analysis (frozen)", f"Q1 response, {g} events: index change (placebo SD)",
                     q1, f"group == {g}, measure == index, window == response", E, lambda g=g: q1row(g)()["est"]))
        n.append(Num(f"ev_q1_{g}_ci", "Event analysis (frozen)", f"Q1 response, {g} events: 95% CI", q1,
                     f"group == {g}, measure == index", E, lambda g=g: _ci(q1row(g)())))
        n.append(Num(f"ev_q1_{g}_p", "Event analysis (frozen)", f"Q1 response, {g} events: permutation p", q1,
                     f"group == {g}, measure == index", E, lambda g=g: q1row(g)()["p_perm"]))
        n.append(Num(f"ev_q1_{g}_n", "Event analysis (frozen)", f"Q1 response, {g} events: n events", q1,
                     f"group == {g}, measure == index", E, lambda g=g: q1row(g)()["n"]))
    n.append(Num("ev_q1_comm_share_p90", "Event analysis (frozen)", "Q1: share of communication events above country placebo p90",
                 q1, "group == communication, measure == index", E, lambda: q1row("communication")()["share_above_p90"]))
    for m in ["gt_circumvention__VPN", "gt_circumvention__proxy", "tor_relay", "tor_bridge"]:
        for w in ["response", "persistence"]:
            n.append(Num(f"ev_q1_{m}_{w}", "Event analysis (frozen)", f"{m}, restriction events, {w}: change (log)",
                         q1, f"group == restriction, measure == {m}, window == {w}", E,
                         lambda m=m, w=w: _row(q1, group="restriction", measure=m, window=w)["est"]))
            n.append(Num(f"ev_q1_{m}_{w}_p", "Event analysis (frozen)", f"{m}, restriction events, {w}: permutation p",
                         q1, f"group == restriction, measure == {m}, window == {w}", E,
                         lambda m=m, w=w: _row(q1, group="restriction", measure=m, window=w)["p_perm"]))
    n.append(Num("ev_q1_proxy_anticipation_p", "Event analysis (frozen)", "Proxy searches before predictable events: permutation p",
                 q1, "group == restriction/predictable, measure == gt_circumvention__proxy, window == anticipation", E,
                 lambda: _row(q1, group="restriction/predictable", measure="gt_circumvention__proxy", window="anticipation")["p_perm"]))
    n.append(Num("ev_q1_bitcoin_failure", "Event analysis (frozen)", "Bitcoin searches after financial failures: change (log)",
                 q1, "group == failure, measure == gt_crypto__Bitcoin, window == response", E,
                 lambda: _row(q1, group="failure", measure="gt_crypto__Bitcoin", window="response")["est"]))
    n.append(Num("ev_q1_bitcoin_failure_p", "Event analysis (frozen)", "Bitcoin searches after financial failures: permutation p",
                 q1, "group == failure, measure == gt_crypto__Bitcoin, window == response", E,
                 lambda: _row(q1, group="failure", measure="gt_crypto__Bitcoin", window="response")["p_perm"]))
    q2 = "events/main_q2.csv"
    n.append(Num("ev_q2_diff", "Event analysis (frozen)", "Q2 anticipation, predictable minus sudden (placebo SD)", q2,
                 "test == predictable - sudden", E, lambda: _row(q2, test="predictable - sudden")["est"]))
    n.append(Num("ev_q2_p", "Event analysis (frozen)", "Q2 anticipation difference: one-sided permutation p", q2,
                 "test == predictable - sudden", E, lambda: _row(q2, test="predictable - sudden")["p_perm"]))
    q3 = "events/main_q3.csv"
    n.append(Num("ev_q3_est", "Event analysis (frozen)", "Q3 persistence vs placebo (placebo SD)", q3,
                 "test == persistence vs placebo", E, lambda: _row(q3, test="persistence vs placebo")["est"]))
    n.append(Num("ev_q3_p", "Event analysis (frozen)", "Q3 persistence vs placebo: permutation p", q3,
                 "test == persistence vs placebo", E, lambda: _row(q3, test="persistence vs placebo")["p_perm"]))
    q4 = "events/main_q4.csv"
    for c in ["communication - financial", "comm-restriction - fin-failure", "restriction - failure"]:
        n.append(Num(f"ev_q4_{c}", "Event analysis (frozen)", f"Q4 {c}: difference (placebo SD)", q4, f"contrast == {c}", E,
                     lambda c=c: _row(q4, contrast=c)["est"]))
        n.append(Num(f"ev_q4_{c}_ci90", "Event analysis (frozen)", f"Q4 {c}: 90% CI", q4, f"contrast == {c}", E,
                     lambda c=c: _ci(_row(q4, contrast=c), "ci90_lo", "ci90_hi")))
        n.append(Num(f"ev_q4_{c}_p", "Event analysis (frozen)", f"Q4 {c}: two-sided permutation p", q4, f"contrast == {c}", E,
                     lambda c=c: _row(q4, contrast=c)["p_diff"]))
    rb = "events/robustness.csv"
    n.append(Num("ev_rob_comm_variants_sig", "Event analysis (frozen)",
                 "Robustness: variants with communication response p < 0.05 (of all variants)", rb,
                 "question == Q1, row == communication", "events-robustness",
                 lambda: f"{int((_csv(rb).query('question == \"Q1\" and row == \"communication\"')['p_perm'] < 0.05).sum())} of "
                         f"{len(_csv(rb).query('question == \"Q1\" and row == \"communication\"'))}"))
    n.append(Num("ev_rob_fin_variants_sig", "Event analysis (frozen)",
                 "Robustness: variants with financial response p < 0.05 (of all variants)", rb,
                 "question == Q1, row == financial", "events-robustness",
                 lambda: f"{int((_csv(rb).query('question == \"Q1\" and row == \"financial\"')['p_perm'] < 0.05).sum())} of "
                         f"{len(_csv(rb).query('question == \"Q1\" and row == \"financial\"'))}"))

    # Exploratory
    pt = "explore/profile_tests.csv"
    for ev_, m, w in [("communication", "gt_circumvention__VPN_ctl", "response"),
                      ("communication", "gt_circumvention__VPN_ctl", "weeks_12_26"),
                      ("communication", "gt_circumvention__proxy_ctl", "response"),
                      ("communication", "tor_bridge", "response"),
                      ("financial", "gt_fintopic__usd_ctl", "response"),
                      ("financial", "gt_fintopic__usd_ctl", "weeks_12_26"),
                      ("financial", "gt_fintopic__exchange_rate_ctl", "response"),
                      ("financial", "gt_fintopic__exchange_rate_ctl", "weeks_12_26"),
                      ("financial", "gt_fintopic__gold_ctl", "response"),
                      ("financial", "gt_fintopic__bitcoin_ctl", "response"),
                      ("financial", "tor_relay", "weeks_4_11"),
                      ("communication", "gt_fintopic__exchange_rate_ctl", "response"),
                      ("financial", "gt_circumvention__VPN_ctl", "response")]:
        key = f"ex_profile_{ev_}_{m}_{w}"
        n.append(Num(key, "Exploratory", f"{ev_} events, {m}, {w}: mean change (log) vs placebo",
                     pt, f"events == {ev_}, measure == {m}, window == {w}", X,
                     lambda ev_=ev_, m=m, w=w: _row(pt, events=ev_, measure=m, window=w)["mean"]))
        n.append(Num(key + "_p", "Exploratory", f"{ev_} events, {m}, {w}: one-sided placebo p (n events)",
                     pt, f"events == {ev_}, measure == {m}, window == {w}", X,
                     lambda ev_=ev_, m=m, w=w: f"{_fmt(_row(pt, events=ev_, measure=m, window=w)['p_one_sided'])} "
                                               f"(n = {int(_row(pt, events=ev_, measure=m, window=w)['n_events'])})"))
    eb = "explore/event_blocks_summary.csv"
    for g, m in [("communication", "gt_circumvention__VPN_ctl"), ("financial", "gt_fintopic__exchange_rate_ctl"),
                 ("financial", "gt_fintopic__usd_ctl"), ("financial", "gt_fintopic__gold_ctl"),
                 ("communication", "tor_relay"), ("communication", "tor_bridge")]:
        n.append(Num(f"ex_blocks_{g}_{m}", "Exploratory", f"{g} events, {m}, weeks 0-3: events up / all, median",
                     eb, f"group == {g}, measure == {m}, window == weeks_0_3", X,
                     lambda g=g, m=m: f"{int(_row(eb, group=g, measure=m, window='weeks_0_3')['n_up'])} of "
                                      f"{int(_row(eb, group=g, measure=m, window='weeks_0_3')['n_events'])}, median "
                                      f"{_fmt(_row(eb, group=g, measure=m, window='weeks_0_3')['median'])}"))
    fx = "explore/fx_exposure.csv"
    for m in ["gt_fintopic__exchange_rate_ctl", "gt_fintopic__usd_ctl", "gt_crypto__Bitcoin_ctl", "p2p_volume_ctl", "p2p_premium"]:
        for lag in [0, 1]:
            n.append(Num(f"ex_fx_{m}_lag{lag}", "Exploratory", f"{m}: change per 10% monthly depreciation, lag {lag} (95% CI)",
                         fx, f"measure == {m}, lag_months == {lag}", X,
                         lambda m=m, lag=lag: f"{_fmt(_row(fx, measure=m, lag_months=lag)['effect_of_10pct_dep'])} "
                                              f"{_fmt((0.1 * _row(fx, measure=m, lag_months=lag)['ci_lo'], 0.1 * _row(fx, measure=m, lag_months=lag)['ci_hi']))}"))
    gc = "explore/fin_global_correlation.csv"
    n.append(Num("ex_bitcoin_global_corr", "Exploratory", "Bitcoin interest vs other countries: correlation range across countries",
                 gc, "all rows", X, lambda: (_csv(gc)["corr_with_other_countries"].min(), _csv(gc)["corr_with_other_countries"].max())))
    bw = "explore/fin_bitcoin_event_windows.csv"
    for v in ["as_frozen", "cross_country_control"]:
        n.append(Num(f"ex_bitcoin_events_{v}", "Exploratory", f"Bitcoin around financial events ({v}), response: event minus placebo (p)",
                     bw, f"version == {v}, window == response", X,
                     lambda v=v: f"{_fmt(_row(bw, version=v, window='response')['event_minus_placebo'])} "
                                 f"(p = {_fmt(_row(bw, version=v, window='response')['p_within_case_permutation'])})"))
    return n


def main() -> None:
    rows, out = [], {}
    for x in registry():
        try:
            v = _fmt(x.get())
        except Exception as e:  # a missing or changed result file must be visible, not silent
            v = f"ERROR: {e}"
        out[x.id] = v
        rows.append(x)
    lines = ["# Reported numbers and their sources", "",
             "Generated by `python run.py numbers` from the saved result files. Do not edit by hand.",
             "Each number is read from the file and row shown; the command regenerates that file.", ""]
    for sec in dict.fromkeys(x.section for x in rows):
        lines += [f"## {sec}", "", "| ID | Number | Value | File | Row | Command |", "|---|---|---|---|---|---|"]
        for x in rows:
            if x.section == sec:
                lines.append(f"| `{x.id}` | {x.label} | {out[x.id]} | `results/{x.file}` | {x.where} | `python run.py {x.command}` |")
        lines.append("")
    (R / "NUMBERS.md").write_text("\n".join(lines), encoding="utf-8")
    (R / "numbers.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    errors = [k for k, v in out.items() if v.startswith("ERROR")]
    print("-> results/NUMBERS.md" + (f" ({len(errors)} errors: {errors})" if errors else ""))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
