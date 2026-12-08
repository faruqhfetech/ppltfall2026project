"""Tidy each raw source (week = Sunday week start, month = first day)."""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import RAW, Case

ISO3 = {"LK": "LKA", "LB": "LBN", "SD": "SDN", "ET": "ETH", "MM": "MMR",
        "PK": "PAK", "EG": "EGY", "GH": "GHA", "KE": "KEN", "NG": "NGA"}
NAMES = {"LK": "Sri Lanka", "LB": "Lebanon", "SD": "Sudan", "ET": "Ethiopia", "MM": "Myanmar",
         "PK": "Pakistan", "EG": "Egypt", "GH": "Ghana", "KE": "Kenya", "NG": "Nigeria"}

# #KeepItOn `ordered_by` values that mean a state actor ordered the shutdown.
# #KeepItOn area labels meaning the whole country
NATIONAL_RE = r"nation(?:wide|wde|al)|country[- ]?wide|entire country|all regions|all provincial"

STATE_ACTORS = {"Executive government", "State government", "Local government",
                "Military", "Law enforcement", "Judiciary"}


def week_start(dates: pd.Series) -> pd.Series:
    """Sunday on or before each date."""
    d = pd.to_datetime(dates).dt.normalize()
    return d - pd.to_timedelta((d.dt.weekday + 1) % 7, unit="D")


def _one(pattern: str) -> Path:
    hits = glob.glob(str(pattern))
    if not hits:
        raise FileNotFoundError(pattern)
    return Path(hits[0])


# Tor

def tor_daily(case: Case) -> pd.DataFrame:
    """Daily relay users, bridge users, and bridge users by transport."""
    relay = pd.read_csv(_one(RAW / "tor" / f"{case.id}_relay_*.csv"), comment="#")
    bridge = pd.read_csv(_one(RAW / "tor" / f"{case.id}_bridge_2*.csv"), comment="#")
    trans = pd.read_csv(_one(RAW / "tor" / f"{case.id}_bridge_transport_*.csv"), comment="#")
    trans["users"] = (trans["low"] + trans["high"]) / 2  # Tor Metrics gives a range per transport
    trans = trans.pivot_table(index="date", columns="transport", values="users", aggfunc="sum")
    out = (relay.set_index("date")[["users", "frac"]]
           .rename(columns={"users": "tor_relay", "frac": "tor_relay_frac"})
           .join(bridge.set_index("date")[["users"]].rename(columns={"users": "tor_bridge"}), how="outer")
           .join(trans.add_prefix("tor_bridge_").rename(columns=lambda c: c.replace("<OR>", "vanilla")), how="outer"))
    out.index = pd.to_datetime(out.index)
    return out.rename_axis("date").reset_index()


# Google Trends

def gtrends_weekly(case: Case) -> pd.DataFrame:
    """Average of repeated pulls per term; one column per term, plus pull counts."""
    frames = []
    for f in glob.glob(str(RAW / "gtrends" / case.id / "*.csv")):
        m = re.match(rf"{case.id}_(\w+?)__(.+?)_\d{{4}}-\d\d-\d\d_\d{{4}}-\d\d-\d\d_pull(\d+)\.csv", Path(f).name)
        if not m:
            continue  # old joint-request files, if any
        group, term, pull = m.groups()
        d = pd.read_csv(f)
        d = d[~d["isPartial"].astype(str).eq("True")]
        frames.append(pd.DataFrame({"week": pd.to_datetime(d["date"]), "col": f"gt_{group}__{term}",
                                    "value": d.iloc[:, 1].astype(float), "pull": int(pull)}))
    if not frames:
        return pd.DataFrame(columns=["week"])
    long = pd.concat(frames)
    mean = long.pivot_table(index="week", columns="col", values="value", aggfunc="mean")
    sd = long.pivot_table(index="week", columns="col", values="value", aggfunc="std").add_suffix("_sd")
    n = long.groupby("col")["pull"].nunique()
    # chain-linked re-pulls replace flattened series
    for f in glob.glob(str(RAW / "gtrends_chain" / f"{case.id}__*.csv")):
        term = Path(f).stem.split("__", 1)[1]
        col = next((c for c in mean.columns if c.endswith("__" + term)), None)
        if col is None:
            continue
        ch = pd.read_csv(f, parse_dates=["week"]).set_index("week")["value"]
        mean[col] = ch.reindex(mean.index)
        sd = sd.drop(columns=[col + "_sd"], errors="ignore")
    out = mean.join(sd).reset_index()
    out.attrs["pulls"] = n.to_dict()
    return out


# IODA

IODA_KEEP = ["bgp", "ping-slash24", "merit-nt", "gtr-norm"]


def ioda_daily(case: Case) -> pd.DataFrame:
    """Daily mean of each IODA signal (30-min or 5-min native steps)."""
    rows = []
    for f in sorted(glob.glob(str(RAW / "ioda" / case.id / "*.json"))):
        for grp in json.load(open(f, encoding="utf-8"))["data"]:
            for s in grp:
                if s["datasource"] not in IODA_KEEP or not s["values"]:
                    continue
                t = pd.to_datetime(s["from"] + np.arange(len(s["values"])) * s["step"], unit="s")
                rows.append(pd.DataFrame({"ts": t, "src": s["datasource"],
                                          "v": pd.to_numeric(pd.Series(s["values"]), errors="coerce")}))
    if not rows:
        return pd.DataFrame(columns=["date"])
    d = pd.concat(rows)
    d["date"] = d["ts"].dt.normalize()
    out = d.pivot_table(index="date", columns="src", values="v", aggfunc="mean")
    out.columns = ["ioda_" + c.replace("-", "_") for c in out.columns]
    return out.reset_index()


# OONI

def ooni_daily(case: Case) -> pd.DataFrame:
    """Daily measurement and anomaly counts per test (tor, psiphon, web_connectivity)."""
    out = None
    for test in ["tor", "psiphon", "web_connectivity"]:
        r = json.load(open(_one(RAW / "ooni" / f"{case.id}_{test}_*.json"), encoding="utf-8"))["result"]
        d = pd.DataFrame(r)
        if d.empty:
            continue
        d["date"] = pd.to_datetime(d["measurement_start_day"])
        d = d.set_index("date")
        d = pd.DataFrame({f"ooni_{test}_n": d["measurement_count"],
                          f"ooni_{test}_anom": d["anomaly_count"] + d["confirmed_count"]})
        out = d if out is None else out.join(d, how="outer")
    return (out if out is not None else pd.DataFrame()).rename_axis("date").reset_index()


# #KeepItOn

def keepiton_events() -> pd.DataFrame:
    """#KeepItOn events in case countries, coded ORDERED / NON_STATE / UNCLEAR."""
    k = pd.read_excel(_one(RAW / "keepiton" / "#KeepItOn STOP Data 2016-2025 [[]Public[]].xlsx"),
                      sheet_name="Combined (2016-2025)")
    k["event_id"] = np.arange(len(k))
    k["country"] = k["country"].astype(str).str.split(";")
    k = k.explode("country")
    k["country"] = k["country"].str.strip()
    name_to_id = {v: c for c, v in NAMES.items()}
    k = k[k["country"].isin(name_to_id)].copy()
    k["case_id"] = k["country"].map(name_to_id)
    k["start"] = pd.to_datetime(k["start_date"], errors="coerce").dt.normalize()
    k["end"] = pd.to_datetime(k["end_date"], errors="coerce").dt.normalize()
    k["ongoing"] = k["end"].isna()
    ordered_by = k["ordered_by"].fillna("Unknown")
    k["code"] = np.where(ordered_by.isin(STATE_ACTORS), "ORDERED",
                         np.where(ordered_by.eq("Non-government"), "NON_STATE", "UNCLEAR"))
    # blank area names stay non-national
    area = k["area_name"].fillna("").astype(str).str.lower()
    k["national"] = area.str.contains(NATIONAL_RE, regex=True)
    k["area_missing"] = k["area_name"].isna()
    k["full_shutdown"] = k["shutdown_extent"].astype(str).str.contains("Full", case=False)
    # manual corrections override the rule-based code
    review = RAW.parent.parent / "coding" / "review_queue_coded.csv"
    k["code_source"] = "rule"
    if review.exists():
        r = pd.read_csv(review)[["event_id", "case_id", "code_final"]].dropna(subset=["code_final"])
        k = k.merge(r, on=["event_id", "case_id"], how="left")
        hit = k["code_final"].notna()
        k.loc[hit, "code"] = k.loc[hit, "code_final"]
        k.loc[hit, "code_source"] = "review"
        k = k.drop(columns="code_final")
    keep = ["event_id", "case_id", "start", "end", "ongoing", "code", "code_source", "area_missing", "ordered_by", "actual_cause",
            "shutdown_type", "shutdown_extent", "national", "full_shutdown", "area_name", "geo_scope",
            "affected_network", "info_source_link"]
    return k[keep].sort_values(["case_id", "start"]).reset_index(drop=True)


def keepiton_daily(case: Case, events: pd.DataFrame) -> pd.DataFrame:
    """Daily restriction flags within the case window. Ongoing events run to the window end."""
    days = pd.date_range(case.start, case.end, freq="D")
    out = pd.DataFrame({"date": days})
    ev = events[events["case_id"] == case.id]
    for col, mask in {"kio_any": slice(None),
                      "kio_ordered": ev["code"].eq("ORDERED"),
                      "kio_ordered_national": ev["code"].eq("ORDERED") & ev["national"],
                      "kio_ordered_national_full": ev["code"].eq("ORDERED") & ev["national"] & ev["full_shutdown"]}.items():
        flag = np.zeros(len(days), dtype=int)
        for _, e in ev[mask].iterrows():
            if pd.isna(e["start"]):
                continue
            end = e["end"] if pd.notna(e["end"]) else pd.Timestamp(case.end)
            flag |= ((days >= e["start"]) & (days <= end)).astype(int)
        out[col] = flag
    return out


# ACLED

def acled_weekly() -> pd.DataFrame:
    """Weekly event counts by type and fatalities, per case country."""
    f = _one(RAW / "acled" / "*.csv")
    d = pd.read_csv(f, usecols=["event_date", "country", "event_type", "fatalities"])
    name_to_id = {v: c for c, v in NAMES.items()}
    d = d[d["country"].isin(name_to_id)].copy()
    d["case_id"] = d["country"].map(name_to_id)
    d["week"] = week_start(d["event_date"])
    d["event_type"] = ("acled_" + d["event_type"].str.lower()
                       .str.replace(r"[^a-z]+", "_", regex=True).str.strip("_"))
    counts = d.pivot_table(index=["case_id", "week"], columns="event_type", values="fatalities",
                           aggfunc="size", fill_value=0)
    fat = d.groupby(["case_id", "week"])["fatalities"].sum().rename("acled_fatalities")
    return counts.join(fat).reset_index()


# monthly macro

def macro_monthly() -> pd.DataFrame:
    """Official FX and reserves (World Bank GEM) + Lebanon parallel FX (World Bank RTFX)."""
    rows = []
    for f in glob.glob(str(RAW / "macro" / "*.json")):
        code, label = Path(f).stem.split("_", 1)
        for x in json.load(open(f, encoding="utf-8"))[1]:
            if x["value"] is None:
                continue
            y, m = x["date"].split("M")
            rows.append({"case_id": code, "month": pd.Timestamp(int(y), int(m), 1), "var": label, "value": x["value"]})
    out = pd.DataFrame(rows).pivot_table(index=["case_id", "month"], columns="var", values="value").reset_index()
    p = pd.read_csv(_one(RAW / "fx_parallel" / "LBN_RTFX_*" / "LBN_RTFX_*.csv"))
    p = p[p["mkt_name"] == "Market Average"]
    p = pd.DataFrame({"case_id": "LB", "month": pd.to_datetime(p["price_date"]),
                      "fx_parallel_lcu_per_usd": p["exchange_rate_unofficial"]})
    out = out.merge(p, on=["case_id", "month"], how="outer").sort_values(["case_id", "month"])
    # 12-month changes on the full monthly history
    fx = out["fx_parallel_lcu_per_usd"].where(out["fx_parallel_lcu_per_usd"].notna(), out["fx_lcu_per_usd"])
    g = out.assign(_fx=np.log(fx), _res=np.log(out["reserves_usd_mn"])).groupby("case_id")
    out["fx_dep_12m"] = g["_fx"].diff(12)
    out["reserves_drop_12m"] = -g["_res"].diff(12)
    return out


# annual

def annual() -> pd.DataFrame:
    """FSI (total + sub-indicators), V-Dem selection, UNHCR, WDI, per case country-year."""
    name_to_id = {v: c for c, v in NAMES.items()}
    # FSI official
    fsi = []
    for f in glob.glob(str(RAW / "fsi" / "fsi-20*.xlsx")):
        d = pd.read_excel(f)
        d["Country"] = d["Country"].astype(str).str.strip()
        d["year"] = int(re.search(r"(20\d\d)", Path(f).name).group(1))
        fsi.append(d)
    fsi = pd.concat(fsi)
    fsi = fsi[fsi["Country"].isin(name_to_id)]
    fsi["case_id"] = fsi["Country"].map(name_to_id)
    sub = [c for c in fsi.columns if re.match(r"^[PSECX]\d:", str(c))]
    fsi = fsi[["case_id", "year", "Total"] + sub].rename(columns={"Total": "fsi_total"})
    fsi = fsi.rename(columns={c: "fsi_" + c.split(":")[0].lower() for c in sub})
    # FSI 2024 totals from Mendeley
    m = pd.read_excel(_one(RAW / "fsi" / "Fragile*" / "*" / "data_FragileStatesIndex.xlsx"), sheet_name="Long form")
    m["Country"] = m["Country"].astype(str).str.strip()
    m = m[m["Country"].isin(name_to_id) & (m["Year"] > fsi["year"].max())]
    m = pd.DataFrame({"case_id": m["Country"].map(name_to_id), "year": m["Year"], "fsi_total": m["FSI"].round(1)})
    fsi = pd.concat([fsi, m], ignore_index=True)
    # V-Dem
    vcols = {"v2smgovshut": "vdem_shutdown_practice", "v2smgovshutcap": "vdem_shutdown_capacity",
             "v2smgovfilprc": "vdem_filtering_practice", "v2smgovfilcap": "vdem_filtering_capacity",
             "v2smgovsm": "vdem_social_media_monitoring", "v2x_libdem": "vdem_libdem",
             "v2x_polyarchy": "vdem_polyarchy", "v2stfisccap": "vdem_fiscal_capacity",
             "v2svstterr": "vdem_territorial_control"}
    v = pd.read_csv(_one(RAW / "vdem" / "V-Dem-CY-*.csv"), usecols=["country_text_id", "year"] + list(vcols))
    iso_to_id = {v_: k for k, v_ in ISO3.items()}
    v = v[v["country_text_id"].isin(iso_to_id) & (v["year"] >= 2010)]
    v = v.assign(case_id=v["country_text_id"].map(iso_to_id)).drop(columns="country_text_id").rename(columns=vcols)
    # UNHCR
    u = []
    for f in glob.glob(str(RAW / "unhcr" / "*_by_origin.json")):
        code = Path(f).stem.split("_")[0]
        for x in json.load(open(f, encoding="utf-8"))["items"]:
            num = lambda k: pd.to_numeric(x.get(k), errors="coerce")
            u.append({"case_id": code, "year": x["year"], "unhcr_refugees": num("refugees"),
                      "unhcr_asylum_seekers": num("asylum_seekers"), "unhcr_idps": num("idps")})
    u = pd.DataFrame(u).groupby(["case_id", "year"]).sum(min_count=1).reset_index()
    # WDI
    w = []
    for ind, name in {"IT.NET.USER.ZS": "wdi_internet_pct", "SP.POP.TOTL": "wdi_population"}.items():
        for x in json.load(open(RAW / "worldbank" / f"{ind}.json", encoding="utf-8"))[1]:
            if x["value"] is not None:
                w.append({"case_id": x["country"]["id"], "year": int(x["date"]), "var": name, "value": x["value"]})
    w = pd.DataFrame(w).pivot_table(index=["case_id", "year"], columns="var", values="value").reset_index()
    out = fsi
    for t in [v, u, w]:
        out = out.merge(t, on=["case_id", "year"], how="outer")
    return out.sort_values(["case_id", "year"]).reset_index(drop=True)
