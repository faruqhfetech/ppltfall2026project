"""Q1-Q4: placebo comparisons, within-country permutation tests, country bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["case_id", "measure", "window"]
SOURCES_Q13 = ["restriction", "failure", "non_state"]


# scaling

def placebo_sd(pl: pd.DataFrame) -> pd.DataFrame:
    """Placebo SD per measure x window (pooled over cases)."""
    sd = pl.dropna(subset=["change"]).groupby(["measure", "window"])["change"].std(ddof=1)
    return sd.where(sd > 1e-9).rename("psd").reset_index()


def placebo_p90(pl: pd.DataFrame, cases, min_case: int) -> pd.DataFrame:
    """90th percentile of placebo changes per case, measure and window."""
    ok = pl.dropna(subset=["change"])
    pooled = ok.groupby(["measure", "window"])["change"].quantile(0.9)
    case = ok.groupby(KEY)["change"].agg(["count", lambda s: s.quantile(0.9)])
    rows = []
    for c in cases:
        for (m, w), q in pooled.items():
            if (c, m, w) in case.index and case.loc[(c, m, w), "count"] >= min_case:
                q = case.loc[(c, m, w)].iloc[1]
            rows.append((c, m, w, float(q)))
    return pd.DataFrame(rows, columns=KEY + ["p90"])


def add_index(sc: pd.DataFrame, sd: pd.DataFrame) -> pd.DataFrame:
    """Append domain indices (mean of placebo-SD-scaled components) as extra measures."""
    z = sc.merge(sd, on=["measure", "window"], how="left")
    z["change"] = z["change"] / z["psd"]
    rows = []
    for dom in ["communication", "financial"]:
        g = z[z["domain"] == dom].groupby(["uid", "case_id", "window"])["change"].mean().reset_index()
        g["measure"], g["domain"] = f"index_{dom}", dom
        rows.append(g)
    return pd.concat([sc] + rows, ignore_index=True)


# resampling

def cluster_boot(case: np.ndarray, X: np.ndarray, B: int, rng: np.random.Generator) -> np.ndarray:
    """Column sums over B resamples of cases, then rows within cases."""
    codes, inv = np.unique(case, return_inverse=True)
    K = len(codes)
    M = np.zeros((B, K), dtype=int)
    np.add.at(M, (np.repeat(np.arange(B), K), rng.integers(0, K, B * K)), 1)
    out = np.zeros((B, X.shape[1]))
    for c in range(K):
        Xc = X[inv == c]
        mx = M[:, c].max()
        if mx == 0:
            continue
        S = Xc[rng.integers(0, len(Xc), (B, mx, len(Xc)))].sum(axis=2)          # B x mx x m
        cs = np.concatenate([np.zeros((B, 1, X.shape[1])), np.cumsum(S, axis=1)], axis=1)
        out += cs[np.arange(B), M[:, c]]
    return out


def boot_means(case, cols: list[np.ndarray], B: int, rng) -> np.ndarray:
    """Bootstrap group means; each col holds values, NaN outside the group."""
    X = np.column_stack([np.nan_to_num(v) for v in cols] + [np.isfinite(v).astype(float) for v in cols])
    s = cluster_boot(np.asarray(case), X, B, rng)
    k = len(cols)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s[:, :k] / s[:, k:]


def perm_null(case: np.ndarray, x: np.ndarray, lab: np.ndarray, B: int, rng) -> np.ndarray:
    """Null draws of mean(x[lab]) - mean(x[~lab]) with labels shuffled within case."""
    na, nb = lab.sum(), (~lab).sum()
    total = x.sum()
    sa = np.zeros(B)
    for c in np.unique(case):
        i = case == c
        v, k = x[i], lab[i].sum()
        if k == 0:
            continue
        if k == len(v):
            sa += v.sum()
            continue
        perm = np.argsort(rng.random((B, len(v))), axis=1)[:, :k]
        sa += v[perm].sum(axis=1)
    return sa / na - (total - sa) / nb


def _ci(x: np.ndarray, level: float) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    a = (1 - level) / 2
    return (float(np.quantile(x, a)), float(np.quantile(x, 1 - a))) if len(x) else (np.nan, np.nan)


def _strat(case, va, vb) -> float:
    num = den = 0.0
    for c in np.unique(case):
        a, b = va[case == c], vb[case == c]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) and len(b):
            w = len(a) * len(b) / (len(a) + len(b))
            num, den = num + w * (a.mean() - b.mean()), den + w
    return num / den if den else np.nan


def _strat_boot(case, va, vb, B: int, rng) -> np.ndarray:
    """Cluster bootstrap of _strat: cases with replacement, units within case."""
    codes = np.unique(case)
    parts = []
    for c in codes:
        a, b = va[case == c], vb[case == c]
        parts.append((a[np.isfinite(a)], b[np.isfinite(b)]))
    out = np.empty(B)
    for i in range(B):
        num = den = 0.0
        for k in rng.integers(0, len(codes), len(codes)):
            a, b = parts[k]
            if len(a) and len(b):
                a, b = a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]
                w = len(a) * len(b) / (len(a) + len(b))
                num, den = num + w * (a.mean() - b.mean()), den + w
        out[i] = num / den if den else np.nan
    return out


# building blocks

def vs_placebo(ev: pd.DataFrame, pl: pd.DataFrame, cfg: dict, rng, label: dict) -> dict:
    """Event minus placebo change: CI, permutation p, share above p90."""
    e = cfg["events"]
    ev = ev.dropna(subset=["change"])
    pl = pl[pl["case_id"].isin(ev["case_id"])].dropna(subset=["change"])
    n = len(ev)
    out = {**label, "n": n, "n_cases": ev["case_id"].nunique(), "n_placebo": len(pl)}
    if n == 0 or len(pl) < 2:
        return out
    case = np.r_[ev["case_id"].to_numpy(), pl["case_id"].to_numpy()]
    x = np.r_[ev["change"].to_numpy(), pl["change"].to_numpy()]
    lab = np.r_[np.ones(n, bool), np.zeros(len(pl), bool)]
    est = x[lab].mean() - x[~lab].mean()
    bm = boot_means(case, [np.where(lab, x, np.nan), np.where(~lab, x, np.nan)], e["bootstrap"], rng)
    lo, hi = _ci(bm[:, 0] - bm[:, 1], 1 - e["alpha"])
    null = perm_null(case, x, lab, e["permutations"], rng)
    desc = n < e["min_group_n"]
    out.update(est=est, ci_lo=lo, ci_hi=hi,
               p_perm=np.nan if desc else (1 + (null >= est - 1e-12).sum()) / (1 + len(null)),
               share_above_p90=(ev["change"] > ev["p90"]).mean(), descriptive=desc)
    return out


def two_groups(d: pd.DataFrame, a: pd.Series, b: pd.Series, cfg: dict, rng, label: dict,
               margins: list[float] | None = None, permute: bool = False) -> dict:
    """Within-case difference between groups a and b."""
    e = cfg["events"]
    va, vb = d["change"].where(a).to_numpy(), d["change"].where(b).to_numpy()
    na, nb = int(np.isfinite(va).sum()), int(np.isfinite(vb).sum())
    out = {**label, "n_a": na, "n_b": nb}
    if na == 0 or nb == 0:
        return out
    # within-case contrast: weighted mean over cases having both groups of
    # (mean a - mean b), weight n_a n_b / (n_a + n_b); case-level shifts cancel
    case = d["case_id"].to_numpy()
    est = _strat(case, va, vb)
    diff = _strat_boot(case, va, vb, e["bootstrap"], rng)
    desc = min(na, nb) < e["min_group_n"]
    lo, hi = _ci(diff, 1 - e["alpha"])
    lo90, hi90 = _ci(diff, 1 - 2 * e["alpha"])
    f = diff[np.isfinite(diff)]
    out.update(est=est, ci_lo=lo, ci_hi=hi, ci90_lo=lo90, ci90_hi=hi90, descriptive=desc,
               p_boot=np.nan if desc else min(1.0, 2 * min((f <= 0).mean(), (f >= 0).mean())))
    sel = (a | b).to_numpy() & d["change"].notna().to_numpy()
    cs, x, lab = case[sel], d["change"].to_numpy()[sel], a.to_numpy()[sel]
    null = np.empty(e["permutations"])
    for i in range(len(null)):
        lp = lab.copy()
        for c in np.unique(cs):
            j = np.flatnonzero(cs == c)
            lp[j] = rng.permutation(lab[j])
        null[i] = _strat(cs, np.where(lp, x, np.nan), np.where(~lp, x, np.nan))
    # two-sided within-case permutation p
    out["p_diff"] = np.nan if desc else (1 + (np.abs(null) >= abs(est) - 1e-12).sum()) / (1 + len(null))
    if permute:
        out["p_perm"] = np.nan if desc else (1 + (null >= est - 1e-12).sum()) / (1 + len(null))
    for m in margins or []:
        out[f"equiv_{m}"] = bool((not desc) and (-m < lo90) and (hi90 < m))
    return out


# Q1-Q4

def run(sc_ev: pd.DataFrame, sc_pl: pd.DataFrame, events: pd.DataFrame, cfg: dict,
        rng: np.random.Generator, q4_uids: set | None = None) -> dict[str, pd.DataFrame]:
    """Q1-Q4 from event and placebo score tables."""
    e = cfg["events"]
    cases = sorted(set(sc_ev["case_id"]) | set(sc_pl["case_id"]))
    sd = placebo_sd(sc_pl)
    ev_all, pl_all = add_index(sc_ev, sd), add_index(sc_pl, sd)
    p90 = placebo_p90(pl_all, cases, e["placebo_min_case"])
    meta = events[["event_uid", "domain", "source_type", "subtype", "predictability"]].rename(
        columns={"event_uid": "uid", "domain": "ev_domain"})
    d = ev_all.merge(meta, on="uid").merge(p90, on=KEY, how="left").dropna(subset=["change"])
    own = d[d["domain"] == d["ev_domain"]]                 # each event on its own domain's measures
    is_idx = own["measure"].str.startswith("index_")
    idx = own[is_idx & own["source_type"].isin(SOURCES_Q13)]

    def win(x, w):
        return x[x["window"] == w].reset_index(drop=True)

    def vp(sub, w, label):
        """Events in `sub` vs placebos on the same measure(s) and window."""
        rows = []
        for m, g in win(sub, w).groupby("measure"):
            rows.append(vs_placebo(g, pl_all[(pl_all["measure"] == m) & (pl_all["window"] == w)],
                                   cfg, rng, {**label, "measure_used": m}))
        if len(rows) <= 1:
            return rows[0] if rows else {**label, "n": 0}
        # both domains: pool events and placebos
        ev = win(sub, w)
        pl = pd.concat([pl_all[(pl_all["measure"] == m) & (pl_all["window"] == w)
                               & pl_all["case_id"].isin(ev.loc[ev["measure"] == m, "case_id"])]
                        for m in ev["measure"].unique()])
        return vs_placebo(ev, pl, cfg, rng, {**label, "measure_used": "own-domain index"})

    out = {}
    # Q1 response: index by group; components in log units for every window
    rows = [vp(idx, "response", {"group": "all", "measure": "index", "window": "response"})]
    for col, vals in [("ev_domain", ["communication", "financial"]), ("source_type", SOURCES_Q13)]:
        for v in vals:
            rows.append(vp(idx[idx[col] == v], "response", {"group": v, "measure": "index", "window": "response"}))
    comp = own[~is_idx & own["source_type"].isin(SOURCES_Q13)]
    for (m, src), g in comp.groupby(["measure", "source_type"]):
        for w in ["anticipation", "response", "persistence"]:
            sub = g[g["predictability"] == "predictable"] if w == "anticipation" else g
            grp = f"{src}/predictable" if w == "anticipation" else src
            rows.append(vp(sub, w, {"group": grp, "measure": m, "window": w}))
    out["q1"] = pd.DataFrame(rows)
    # Q2 anticipation: predictable vs sudden; each vs placebo
    a = win(idx, "anticipation")
    pred, sud = a["predictability"] == "predictable", a["predictability"] == "sudden"
    out["q2"] = pd.DataFrame([
        two_groups(a, pred, sud, cfg, rng, {"test": "predictable - sudden"}, permute=True),
        vp(a[pred], "anticipation", {"test": "predictable vs placebo"}),
        vp(a[sud], "anticipation", {"test": "sudden vs placebo"}),
    ])
    # Q3 persistence: vs placebo and vs 0
    p = win(idx, "persistence")
    r0 = {"test": "persistence vs 0", "n": len(p)}
    if len(p):
        bm = boot_means(p["case_id"], [p["change"].to_numpy()], e["bootstrap"], rng)[:, 0]
        lo, hi = _ci(bm, 1 - e["alpha"])
        desc = len(p) < e["min_group_n"]
        r0.update(n_cases=p["case_id"].nunique(), est=p["change"].mean(), ci_lo=lo, ci_hi=hi,
                  descriptive=desc, p_boot=np.nan if desc else float((bm[np.isfinite(bm)] <= 0).mean()),
                  share_above_baseline=(p["change"] > 0).mean())
    out["q3"] = pd.DataFrame([vp(p, "persistence", {"test": "persistence vs placebo"}), r0])
    # Q4 response, 2x2 domain x source, placebo-SD units (no non-state events)
    r = idx[idx["source_type"].isin(["restriction", "failure"])]
    if q4_uids is not None:
        r = r[r["uid"].isin(q4_uids)]
    r = win(r, "response")
    pr = pl_all[pl_all["window"] == "response"].groupby("measure")["change"]
    # scale each index by its placebo spread
    r["change"] = r["change"] / r["measure"].map(pr.std(ddof=1))
    out["q4_cells"] = pd.DataFrame([
        vp(r[(r["ev_domain"] == dom) & (r["source_type"] == src)], "response", {"domain": dom, "source": src})
        for dom in ["communication", "financial"] for src in ["restriction", "failure"]])
    m = e["equivalence_margins"]
    com, fin = r["ev_domain"] == "communication", r["ev_domain"] == "financial"
    res, fail = r["source_type"] == "restriction", r["source_type"] == "failure"
    out["q4"] = pd.DataFrame([
        two_groups(r, com & res, fin & fail, cfg, rng, {"contrast": "comm-restriction - fin-failure"}, m),
        two_groups(r, com, fin, cfg, rng, {"contrast": "communication - financial"}, m),
        two_groups(r, res, fail, cfg, rng, {"contrast": "restriction - failure"}, m),
    ])
    out["scores"] = d
    out["placebo_scores"] = pl_all
    out["placebo_n"] = sc_pl.groupby("case_id")["uid"].nunique().rename("n_placebo").reset_index()
    return out
