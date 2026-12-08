"""Synthetic data with planted effects, to test the event pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.events import load, pipeline
from src.events.measures import Measure, day, from_series, keep_terms, log_pos, mask_shutdowns, \
    shutdown_days, week_of

CASES = {"AA": (4, 2), "BB": (6, 3), "CC": (3, 2), "DD": (7, 3), "EE": (5, 2),
         "FF": (4, 3), "GG": (6, 2), "HH": (3, 3), "II": (5, 2)}      # main comm, main fin events
GT_LEVEL = {"gt_circumvention__VPN": (35, 60), "gt_circumvention__proxy": (10, 25),
            "gt_circumvention__Psiphon": (0.3, 8), "gt_circumvention__Tor_Browser": (2, 6),
            "gt_crypto__Bitcoin": (35, 60), "gt_crypto__USDT": (0.5, 15), "gt_crypto__Binance": (8, 25)}
N_DAYS = 5 * 365 + 1
# real main-set counts: communication, financial
REAL_CASES = {"EG": (0, 2), "ET": (1, 1), "KE": (2, 0), "LB": (0, 2), "LK": (1, 1),
              "MM": (2, 2), "NG": (1, 3), "PK": (4, 1), "SD": (4, 0)}
TOR_BEFORE = 0   # extra days of Tor history before the 5-year window (full 2016-2025 history)
TOR_AFTER = 0
SCENARIOS = {
    "null": dict(resp=0.0, fin=0.0, antic=0.0, pers=0.0),
    "planted_equal": dict(resp=0.3, fin=None, antic=0.2, pers=0.15),     # fin = calibrated equal
    "planted_unequal": dict(resp=0.3, fin="low", antic=0.2, pers=0.15),  # fin = clearly smaller
}


# series

def _ar1(rng, n, phi, sd):
    e = rng.normal(0, sd * np.sqrt(1 - phi ** 2), n)
    x = np.empty(n)
    x[0] = rng.normal(0, sd)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def _latent(rng, n, step, ar_phi, ar_sd, rw_sd, trend_sd, jump_rate):
    t = np.arange(n) * step
    x = (rng.normal(0, trend_sd) * t / 365
         + rng.uniform(0.04, 0.12) * np.sin(2 * np.pi * t / 365.25 + rng.uniform(0, 2 * np.pi))
         + _ar1(rng, n, ar_phi, ar_sd) + np.cumsum(rng.normal(0, rw_sd, n)))
    jumps = rng.random(n) < jump_rate
    x += np.cumsum(jumps * rng.normal(0, 0.25, n))
    if step == 1:
        x += 0.03 * np.sin(2 * np.pi * t / 7)
    return x


def _add(x: np.ndarray, grain: str, origin: int, anchor: int, k: list[int], val: float) -> None:
    if grain == "day":
        i0, n = anchor + 7 * k[0] - origin, 7 * (k[1] - k[0] + 1)
    else:
        i0, n = (week_of(anchor) - origin) // 7 + k[0], k[1] - k[0] + 1
    x[max(i0, 0):max(i0 + n, 0)] += val


# events

def _place(rng, lo, hi, n, gap):
    """n sorted starts in [lo, hi) at least `gap` days apart (uniform over valid layouts)."""
    slack = hi - lo - gap * (n - 1)
    if slack <= 0:
        raise RuntimeError("could not place events")
    return lo + np.sort(rng.integers(0, slack, n)) + gap * np.arange(n)


def _event(cid, dom, src, sub, start, end, pred, prec="exact", verified="yes", scope="national", note=""):
    d = pd.Timestamp("1970-01-01") + pd.Timedelta(days=int(start))
    e = pd.Timestamp("1970-01-01") + pd.Timedelta(days=int(end)) if end is not None else pd.NaT
    return {"event_uid": f"{cid}-{dom[0].upper()}-{d.date()}-{note or 'm'}", "case_id": cid,
            "domain": dom, "source_type": src, "subtype": sub, "scope": scope, "start": d,
            "start_precision": prec, "end": e, "predictability": pred, "verified": verified,
            "evidence_url": "", "evidence_quote": "", "note": note}


def make_events(rng, cid: str, origin: int, n_comm: int, n_fin: int, gap_weeks: int = 24,
                extras: bool = True) -> pd.DataFrame:
    """Planted events at least `gap_weeks` apart, plus zero-effect extras."""
    lo, hi = origin + 100, origin + N_DAYS - 100 - 15
    starts = _place(rng, lo, hi, n_comm + n_fin, 7 * gap_weeks)
    doms = rng.permutation(["communication"] * n_comm + ["financial"] * n_fin)
    rows = []
    for s, dom in zip(starts, doms):
        pred = rng.choice(["predictable", "sudden", "unclear"], p=[0.45, 0.45, 0.10])
        prec = rng.choice(["exact", "within_week"], p=[0.75, 0.25])
        if dom == "communication":
            src = rng.choice(["restriction", "non_state"], p=[0.88, 0.12])
            sub = rng.choice(["full", "platform", "throttle"], p=[0.3, 0.5, 0.2])
            end = s + int(rng.integers(1, 14)) if sub != "full" or rng.random() < 0.85 else None
        else:
            src = rng.choice(["failure", "restriction"], p=[0.8, 0.2])
            sub = "crypto_ban" if src == "restriction" else rng.choice(["devaluation", "bank_closure", "withdrawal_limit", "cash_shortage"])
            end = None
        rows.append(_event(cid, dom, src, sub, s, end, pred, prec, note="m"))
        rows[-1]["planted"] = True
    # zero-effect extras 3-7 weeks after main events
    hosts = [day(r["start"]) for r in rows if r["source_type"] == "restriction" and r["domain"] == "communication"]
    kinds = [("overlap", "yes", "exact", "national"), ("partial", "partial", "exact", "national"),
             ("regional", "yes", "exact", "regional"), ("undated", "yes", "unknown", "national"),
             ("unverified", "no", "exact", "national")]
    for (note, ver, prec, scope), host in zip(kinds if extras and hosts else [], rng.choice(hosts or [0], len(kinds), replace=len(hosts) < len(kinds))):
        s = int(host + rng.integers(21, 50))
        sub = "full" if note == "overlap" else "platform"
        rows.append(_event(cid, "communication", "restriction", sub, s, s + 3, "sudden", prec, ver, scope, note))
        rows[-1]["planted"] = False
    return pd.DataFrame(rows)


# dataset

def make_dataset(rng, eff: dict, gap_weeks: int = 24, extras: bool = True
                 ) -> tuple[dict[str, dict[str, Measure]], pd.DataFrame, dict]:
    """Measures per case, the event file, and the true (recorded-date) effects."""
    measures, events = {}, []
    for cid, (nc, nf) in CASES.items():
        origin = day("2016-06-01") + int(rng.integers(0, 4 * 365))
        ev = make_events(rng, cid, origin, nc, nf, gap_weeks, extras)
        t0, tn = origin - TOR_BEFORE, N_DAYS + TOR_BEFORE + TOR_AFTER
        lat = {n: ("day", t0, _latent(rng, tn, 1, 0.8, rng.uniform(0.08, 0.12), 0.006, 0.07, 1 / 400))
               for n in ["tor_relay", "tor_bridge"]}
        w0 = week_of(origin)
        nw = (origin + N_DAYS - w0) // 7
        for n, (a, b) in GT_LEVEL.items():
            x = np.log(rng.uniform(a, b)) + _latent(rng, nw, 7, 0.5, rng.uniform(0.12, 0.18), 0.02, 0.07, 0)
            lat[n] = ("week", w0, x)
        # plant at the true start (recorded dates up to 3 days off)
        for r in ev[ev["planted"]].itertuples():
            true = day(r.start)
            if r.start_precision == "within_week":
                shift = int(rng.integers(-3, 4))
                ev.loc[ev["event_uid"] == r.event_uid, "start"] = r.start + pd.Timedelta(days=shift)
            full = r.domain == "communication" and r.subtype == "full"
            resp = (day(r.end) + 1 if pd.notna(r.end) else None) if full else true
            size = eff["resp"] if (r.domain == "communication" or r.source_type == "restriction") else eff["fin"]
            if r.domain == "financial" and r.source_type == "restriction":
                size = eff["fin_restr"]
            for name, (grain, o, x) in lat.items():
                if (name.startswith("gt_crypto")) != (r.domain == "financial"):
                    continue
                if r.predictability == "predictable":
                    _add(x, grain, o, true, [-4, -1], eff["antic"])
                if resp is not None:
                    _add(x, grain, o, resp, [0, 3], size)
                    _add(x, grain, o, resp, [4, 11], eff["pers"])
        ms = {}
        shut = shutdown_days(ev, cid)
        dates = pd.date_range(pd.Timestamp("1970-01-01") + pd.Timedelta(days=t0), periods=tn)
        glob = np.exp(14 + np.cumsum(rng.normal(0, 0.004, tn)))
        for n in ["tor_relay", "tor_bridge"]:
            x = lat[n][2] + rng.choice([0, 1], tn, p=[0.99, 0.01]) * rng.normal(0, 0.8, tn)
            raw = np.exp(x + 3) * glob / 1e6
            for a, b in shut:                       # Tor use collapses during full shutdowns
                raw[max(a - t0, 0):max(b - t0 + 1, 0)] *= 0.02
            raw[rng.random(tn) < 0.03] = np.nan
            s = log_pos(pd.Series(raw, index=dates) / pd.Series(glob, index=dates))
            ms[n] = mask_shutdowns(from_series(n, s, "day"), shut)
        weeks = pd.date_range(pd.Timestamp("1970-01-01") + pd.Timedelta(days=w0), periods=nw, freq="7D")
        gt = pd.DataFrame({n: np.clip(np.round(np.exp(lat[n][2] + rng.choice([0, 1], nw, p=[0.98, 0.02])
                                                       * rng.normal(0, 0.6, nw))), 0, 100)
                           for n in GT_LEVEL}, index=weeks)
        base = pd.Series(np.arange(nw) < 52, index=weeks)
        for t in keep_terms(gt, base, 0.5):
            ms[t] = from_series(t, np.log1p(gt[t]), "week")
        measures[cid] = ms
        events.append(ev)
    return measures, pd.concat(events, ignore_index=True), eff


# checks

def check_filters(cfg: dict) -> list[tuple[str, bool]]:
    """Hand-built events with known main/robust membership."""
    c = "AA"
    rows = [_event(c, "communication", "restriction", "platform", 20000, 20002, "sudden", note="a"),
            _event(c, "financial", "failure", "devaluation", 20050, None, "sudden", note="b"),   # 50d after a
            _event(c, "communication", "restriction", "full", 20300, 20305, "predictable", note="c"),
            _event(c, "communication", "restriction", "platform", 20500, 20501, "sudden", "unknown", note="d"),
            _event(c, "communication", "restriction", "platform", 20700, 20701, "sudden", verified="partial", note="e"),
            _event(c, "communication", "restriction", "platform", 20900, 20901, "sudden", scope="regional", note="f"),
            _event(c, "communication", "non_state", "platform", 21100, 21101, "sudden", note="g"),
            _event(c, "communication", "restriction", "platform", 21140, 21141, "sudden", note="h"),  # after non-state only
            _event("BB", "communication", "restriction", "platform", 20060, 20061, "sudden", note="i"),  # other case
            _event(c, "communication", "restriction", "platform", 21400, 21401, "sudden", verified="no", note="j"),
            _event(c, "communication", "restriction", "platform", 21430, 21431, "sudden", note="k"),  # after unverified
            _event(c, "communication", "restriction", "platform", 20340, 20341, "sudden", note="m")]  # 40d after c
    ev = load.validate(pd.DataFrame(rows).astype({"start": str, "end": str}).replace("NaT", ""))
    sets = load.split(ev, cfg)
    main, q4, robust = sets["q13"], sets["q4"], sets["robust"]
    tag = lambda df: set(df["note"])
    return [("cross-domain overlap (fin b 50d after comm a): kept in Q1-Q3 set, dropped from Q4 set",
             "b" in tag(main) and "b" not in tag(q4) and "a" in tag(q4)),
            ("same-domain overlap (m 40d after c): dropped from both main sets", "m" not in tag(main) | tag(q4)
             and "c" in tag(main) & tag(q4)),
            ("overlapping event kept in robustness set", "b" in tag(robust)),
            ("unknown start date dropped from both", "d" not in tag(main) | tag(robust)),
            ("partial verification -> robustness only", "e" not in tag(main) and "e" in tag(robust)),
            ("regional dropped", "f" not in tag(main) | tag(robust)),
            ("non-state event does not break a clean run-up", "h" in tag(main)),
            ("run-up rule is within case", "i" in tag(main)),
            ("unverified event neither analysed nor blocking", "j" not in tag(robust) and "k" in tag(main))]


def check_dataset(measures, events, main) -> list[tuple[str, bool]]:
    planted = set(events.loc[events["planted"], "event_uid"])
    extras = events[~events["planted"]]
    full_days_missing = True
    for cid, ms in measures.items():
        for a, b in shutdown_days(events, cid):
            for n in ["tor_relay", "tor_bridge"]:
                m = ms[n]
                v = m.values[max(a - m.origin, 0):max(b - m.origin + 1, 0)]
                full_days_missing &= bool(np.isnan(v).all())
    return [("Q1-Q3 set == planted events", set(main["event_uid"]) == planted),
            ("all zero-effect extras dropped from main", not set(extras["event_uid"]) & set(main["event_uid"])),
            ("full-shutdown days missing in Tor", full_days_missing)]


# experiment

def calibrate_fin(cfg: dict, n: int = 15, seed: int = 1) -> tuple[float, float]:
    """Financial effect matching a 0.3 communication response."""
    from src.events import tests as T
    rng = np.random.default_rng(seed)
    inv = {"communication": [], "financial": []}
    for _ in range(n):
        ms, ev, _ = make_dataset(rng, dict(SCENARIOS["null"], fin_restr=0.0))
        main = load.split(ev, cfg)["q13"]
        _, pl = pipeline.scores(ms, ev, main, cfg, rng)
        sd = T.placebo_sd(pl)
        st = sd[sd["window"] == "response"]
        dom = np.where(st["measure"].str.startswith("gt_crypto"), "financial", "communication")
        ix = T.add_index(pl, sd)
        ix = ix[(ix["window"] == "response") & ix["measure"].str.startswith("index_")]
        isd = ix.groupby("measure")["change"].std()
        psd = st.set_index("measure")["psd"]
        for k in inv:   # per case: mean over that case's components of the domain
            for cm in ms.values():
                names = [n for n in cm if n in psd.index and (n.startswith("gt_crypto")) == (k == "financial")]
                if names:
                    inv[k].append(float(np.mean(1 / psd[names])) / isd[f"index_{k}"])
    return 0.3 * np.mean(inv["communication"]) / np.mean(inv["financial"]), 0.3 * np.mean(inv["communication"])


def refine_fin(cfg: dict, d0: float, n: int = 30, seed: int = 2) -> tuple[float, float]:
    """Equal financial effect giving a zero Q4 contrast on average."""
    est = []
    for d in (d0, 1.3 * d0):
        rng = np.random.default_rng(seed)
        eff = dict(resp=0.3, fin=d, fin_restr=d, antic=0.2, pers=0.15)
        vals = []
        for _ in range(n):
            ms, ev, _ = make_dataset(rng, eff)
            sets = load.split(ev, cfg)
            r = pipeline.analyze(ms, ev, sets["q13"], cfg, seed=1, q4=sets["q4"])["q4"]
            vals.append(r.loc[r["contrast"] == "comm-restriction - fin-failure", "est"].iloc[0])
        est.append(np.nanmean(vals))
    slope = (est[1] - est[0]) / (0.3 * d0)
    d = d0 - est[0] / slope
    return d, est[0] - slope * d0   # equal effect; comm response in Q4 units


KEY_TESTS = {
    "Q1 response vs placebo (index, all events)": ("q1", {"group": "all", "measure": "index"}, "p_perm"),
    "Q2 predictable > sudden (anticipation)": ("q2", {"test": "predictable - sudden"}, "p_perm"),
    "Q2 predictable vs placebo": ("q2", {"test": "predictable vs placebo"}, "p_perm"),
    "Q3 persistence vs placebo": ("q3", {"test": "persistence vs placebo"}, "p_perm"),
    "Q3 persistence vs 0": ("q3", {"test": "persistence vs 0"}, "p_boot"),
    "Q4 comm-restriction != fin-failure": ("q4", {"contrast": "comm-restriction - fin-failure"}, "p_diff"),
}
RECOVERY = {  # (measure, group, window) -> effect key
    "tor_relay response (restriction)": ("tor_relay", "restriction", "response", "resp"),
    "tor_relay anticipation (predictable)": ("tor_relay", "restriction/predictable", "anticipation", "antic"),
    "tor_relay persistence": ("tor_relay", "restriction", "persistence", "pers"),
    "VPN response (restriction)": ("gt_circumvention__VPN", "restriction", "response", "resp"),
    "Bitcoin response (failure)": ("gt_crypto__Bitcoin", "failure", "response", "fin"),
}


def _row(tab: pd.DataFrame, where: dict) -> pd.Series | None:
    m = np.ones(len(tab), bool)
    for k, v in where.items():
        m &= (tab[k] == v).to_numpy() if k in tab else False
    return tab[m].iloc[0] if m.any() else None


def _gt_truth(delta: float, level: float = 47.0) -> float:
    """Effect on log1p(count) of a log-scale effect at a typical Bitcoin level."""
    return float(np.log1p(level * np.exp(delta)) - np.log1p(level))


def experiment(cfg: dict, scenario: str, eff: dict, n: int, seed: int, gap_weeks: int = 24,
               extras: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    alpha = cfg["events"]["alpha"]
    hits = {k: [] for k in KEY_TESTS}
    rec = {k: [] for k in RECOVERY}
    q4eq = {m: [] for m in cfg["events"]["equivalence_margins"]}
    checks, q4est, nplac, nmain = [], [], [], []
    for i in range(n):
        ms, ev, _ = make_dataset(rng, eff, gap_weeks, extras)
        sets = load.split(ev, cfg)
        main = sets["q13"]
        checks.append(check_dataset(ms, ev, main) + [
            ("Q4 set == planted events", set(sets["q4"]["event_uid"]) == set(main["event_uid"]))])
        res = pipeline.analyze(ms, ev, main, cfg, seed=int(rng.integers(1 << 31)), q4=sets["q4"])
        nplac.append(res["placebo_n"]["n_placebo"].sum())
        nmain.append(len(main))
        for k, (tab, where, col) in KEY_TESTS.items():
            r = _row(res[tab], where)
            hits[k].append(bool(r is not None and np.isfinite(r.get(col, np.nan)) and r[col] < alpha))
        for k, (m, g, w, key) in RECOVERY.items():
            r = _row(res["q1"], {"measure": m, "group": g, "window": w})
            truth = eff[key] if m.startswith("tor") else _gt_truth(eff[key], 47.0 if "Bitcoin" in m else 47.0)
            if r is not None and np.isfinite(r.get("est", np.nan)):
                rec[k].append((truth, r["est"], r["ci_lo"] <= truth <= r["ci_hi"], r["ci_lo"] > 0))
        r = _row(res["q4"], {"contrast": "comm-restriction - fin-failure"})
        if r is not None:
            q4est.append(r.get("est", np.nan))
            for m in q4eq:
                q4eq[m].append(bool(r.get(f"equiv_{m}", False)))
    return {"scenario": scenario, "n": n, "eff": eff, "hits": {k: np.mean(v) for k, v in hits.items()},
            "rec": {k: (np.mean([x[0] for x in v]), np.mean([x[1] for x in v]), np.std([x[1] for x in v]),
                        np.mean([x[2] for x in v]), np.mean([x[3] for x in v]), len(v)) for k, v in rec.items() if v},
            "q4_equiv": {m: np.mean(v) for m, v in q4eq.items()}, "q4_est": float(np.nanmean(q4est)),
            "checks": {name: all(c[j][1] for c in checks) for j, (name, _) in enumerate(checks[0])},
            "placebos_per_dataset": float(np.mean(nplac)), "main_events": float(np.mean(nmain))}


# report

def main(cfg: dict, n: int, seed: int = 20261009, real_counts: bool = False, tor_full: bool = False) -> str:
    """Run every scenario; return the markdown report."""
    global CASES, TOR_BEFORE, TOR_AFTER
    if real_counts:
        CASES = REAL_CASES
    if tor_full:
        TOR_BEFORE, TOR_AFTER = 3 * 365, 2 * 365

    lines = ["# Event pipeline: simulation report", "",
             "All numbers below come from SIMULATED data with planted effects; no real data were used.", "",
             f"{n} simulated datasets per scenario; {len(CASES)} cases x 5 years "
             f"(Tor: {(N_DAYS + TOR_BEFORE + TOR_AFTER) / 365:.0f} years); "
             f"main events per case (comm, fin): {CASES}; "
             f"bootstrap {cfg['events']['bootstrap']} reps, {cfg['events']['permutations']} permutations; "
             f"alpha = {cfg['events']['alpha']}.", "", "## Filter checks (hand-built event table)", ""]
    for name, ok in check_filters(cfg):
        lines.append(f"- {'PASS' if ok else 'FAIL'}: {name}")
    fin_eq, z_comm = calibrate_fin(cfg)
    fin_eq, z_comm = refine_fin(cfg, fin_eq)
    fin_low = fin_eq * (1 - 1.5 / z_comm)
    effs = {"null": dict(resp=0, fin=0, fin_restr=0, antic=0, pers=0),
            "planted_equal": dict(resp=0.3, fin=fin_eq, fin_restr=fin_eq, antic=0.2, pers=0.15),
            "planted_unequal": dict(resp=0.3, fin=fin_low, fin_restr=fin_eq, antic=0.2, pers=0.15)}
    res = {}
    for i, (name, eff) in enumerate(effs.items()):
        print(f"  {name}", flush=True)
        res[name] = experiment(cfg, name, eff, n, seed + i)
    print("  close events", flush=True)
    close = experiment(cfg, "close", effs["planted_equal"], max(n // 4, 10), seed + 9, gap_weeks=14, extras=False)
    lines += ["", "## Scenarios", "",
              f"- Planted (log units): response +0.3 (communication restriction, non-state); anticipation +0.2 "
              f"(predictable events only); persistence +0.15; financial-failure response {fin_eq:.3f} in "
              f"`planted_equal` (calibrated so its placebo-SD-scaled size equals the communication response, "
              f"{z_comm:.2f} SD) and {fin_low:.3f} in `planted_unequal` (1.5 SD smaller).",
              f"- Main events per dataset: {res['null']['main_events']:.0f}; placebo windows per dataset: "
              f"{res['null']['placebos_per_dataset']:.1f} (cases with fewer than "
              f"{cfg['events']['placebo_min_case']} use pooled placebos).", "",
              "## Dataset checks (every simulated dataset)", ""]
    for name in res["null"]["checks"]:
        ok = all(r["checks"][name] for r in res.values())
        lines.append(f"- {'PASS' if ok else 'FAIL'}: {name}")
    lines += ["", "## Recovery of planted effects (log units, event minus placebo)", "",
              "| scenario | estimate | planted | mean estimate | SD | 95% CI coverage | power (CI > 0) | n datasets |",
              "|---|---|---|---|---|---|---|---|"]
    for name in ["planted_equal", "planted_unequal", "null"]:
        for k, (t, est, sd, cov, pw, nn) in res[name]["rec"].items():
            lines.append(f"| {name} | {k} | {t:.3f} | {est:.3f} | {sd:.3f} | {cov:.2f} | {pw:.2f} | {nn} |")
    lines += ["", f"Design diagnostic ({close['n']} datasets, planted_equal effects, main events only 14 weeks "
              "apart, which the 12-week clean run-up rule allows): the baseline of each event then overlaps the "
              "previous event's persistence window.", "",
              "| estimate | planted | mean estimate | 95% CI coverage |", "|---|---|---|---|"]
    for k, (t, est, sd, cov, pw, nn) in close["rec"].items():
        lines.append(f"| {k} | {t:.3f} | {est:.3f} | {cov:.2f} |")
    lines += ["", "## Tests: rejection rate at alpha = 0.05", "",
              "Null column = false-positive rate; planted columns = power.", "",
              "| test | null | planted_equal | planted_unequal |", "|---|---|---|---|"]
    for k in KEY_TESTS:
        lines.append(f"| {k} | {res['null']['hits'][k]:.3f} | {res['planted_equal']['hits'][k]:.3f} | "
                     f"{res['planted_unequal']['hits'][k]:.3f} |")
    lines += ["", "## Q4 equivalence (comm-restriction vs fin-failure, TOST, placebo-SD units)", "",
              "| scenario | true difference | mean estimate | equiv 0.25 | equiv 0.5 (main) | equiv 1.0 |",
              "|---|---|---|---|---|---|"]
    for name, truth in [("null", 0.0), ("planted_equal", 0.0), ("planted_unequal", 1.5)]:
        q = res[name]["q4_equiv"]
        lines.append(f"| {name} | {truth:.2f} | {res[name]['q4_est']:.2f} | {q[0.25]:.2f} | {q[0.5]:.2f} | {q[1.0]:.2f} |")
    return "\n".join(lines) + "\n"
