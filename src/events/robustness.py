"""Robustness variants: all_verified, runup24, win2/win6, no_seasonal, tor_only/gt_only, exact_dates, drop_<case>."""

from __future__ import annotations

import copy

import pandas as pd

from src.events import load, pipeline


def _windows(cfg: dict, k: int) -> dict:
    """Settings for k-week anticipation and response windows."""
    c = copy.deepcopy(cfg)
    c["events"].update(baseline=[-(k + 8), -(k + 1)], anticipation=[-k, -1],
                       response=[0, k - 1], persistence=[k, 11])
    return c


def headline(res: dict[str, pd.DataFrame], variant: str) -> pd.DataFrame:
    """Q1 (index, all events), Q2 (predictable - sudden), Q3 (vs placebo), Q4 (all contrasts)."""
    rows = []
    q1 = res["q1"]
    for _, r in q1[(q1["measure"] == "index")].iterrows():
        rows.append({"question": "Q1", "row": r["group"], **_pick(r)})
    for _, r in res["q2"].iterrows():
        rows.append({"question": "Q2", "row": r["test"], **_pick(r)})
    for _, r in res["q3"].iterrows():
        rows.append({"question": "Q3", "row": r["test"], **_pick(r)})
    for _, r in res["q4"].iterrows():
        rows.append({"question": "Q4", "row": r["contrast"], **_pick(r)})
    out = pd.DataFrame(rows)
    out.insert(0, "variant", variant)
    return out


def _pick(r: pd.Series) -> dict:
    keys = ["n", "n_a", "n_b", "n_cases", "est", "ci_lo", "ci_hi", "ci90_lo", "ci90_hi",
            "p_perm", "p_diff", "p_boot", "descriptive", "equiv_0.25", "equiv_0.5", "equiv_1.0"]
    return {k: r[k] for k in keys if k in r.index}


def run(ms: dict, ev: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    sets = load.split(ev, cfg)
    variants: list[tuple[str, dict, pd.DataFrame, pd.DataFrame | None, dict, bool]] = [
        ("main", ms, sets["q13"], sets["q4"], cfg, True),
        ("all_verified", ms, sets["robust"], None, cfg, True),
    ]
    c24 = copy.deepcopy(cfg)
    c24["events"]["clean_runup_weeks"] = 24
    s24 = load.split(ev, c24)
    variants.append(("runup24", ms, s24["q13"], s24["q4"], cfg, True))
    for k in (2, 6):
        variants.append((f"win{k}", ms, sets["q13"], sets["q4"], _windows(cfg, k), True))
    variants.append(("no_seasonal", ms, sets["q13"], sets["q4"], cfg, False))
    for name, keep in [("tor_only", lambda m: m.startswith("tor_")),
                       ("gt_only", lambda m: m.startswith("gt_"))]:
        # communication measures only
        sub = {c: {m: v for m, v in d.items() if v.domain == "financial" or keep(m)} for c, d in ms.items()}
        variants.append((name, sub, sets["q13"], sets["q4"], cfg, True))
    ex = {k: v[v["start_precision"] == "exact"] for k, v in sets.items()}
    variants.append(("exact_dates", ms, ex["q13"], ex["q4"], cfg, True))
    for cid in sorted(set(sets["q13"]["case_id"])):
        sub = {c: d for c, d in ms.items() if c != cid}
        variants.append((f"drop_{cid}", sub, sets["q13"][sets["q13"]["case_id"] != cid],
                         sets["q4"][sets["q4"]["case_id"] != cid], cfg, True))
    tabs = []
    for name, m, analysed, q4, c, seasonal in variants:
        print(f"  {name}", flush=True)
        res = pipeline.analyze(m, ev, analysed, c, seasonal=seasonal, q4=q4)
        tabs.append(headline(res, name))
    return pd.concat(tabs, ignore_index=True)
