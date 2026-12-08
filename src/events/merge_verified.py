"""Merge the verified batches into coding/events_final.csv."""

from __future__ import annotations

import pandas as pd

from src.common import ROOT

VERIFY = ROOT / "coding" / "verify"
COLS = ["event_uid", "keepiton_event_ids", "case_id", "domain", "source_type", "subtype", "scope", "start",
        "start_precision", "end", "predictability", "verified", "note"]


def main() -> pd.DataFrame:
    frames = []
    for name in ["batchA_events.csv", "batchB_events.csv", "batchC_events.csv", "financial_events.csv"]:
        d = pd.read_csv(VERIFY / name, dtype=str)
        d["batch"] = name.split("_")[0]
        frames.append(d)
    ev = pd.concat(frames, ignore_index=True)
    for c in COLS:
        if c not in ev:
            ev[c] = pd.NA
    ev["domain"] = ev["domain"].fillna(ev["event_uid"].str.split("-").str[1].map({"C": "communication", "F": "financial"}))
    for c in ["source_type", "subtype", "scope", "start_precision", "predictability", "verified", "domain"]:
        ev[c] = ev[c].str.strip().str.lower()
    ev["start"] = pd.to_datetime(ev["start"], errors="coerce").dt.date
    ev["end"] = pd.to_datetime(ev["end"], errors="coerce").dt.date
    # batch D replaces earlier rows by event_uid
    for f in sorted(VERIFY.glob("batchD?_events.csv")):
        d = pd.read_csv(f, dtype=str)
        d["batch"] = f.name.split("_")[0]
        ev = pd.concat([ev[~ev["event_uid"].isin(d["event_uid"])], d], ignore_index=True)
    dup = ev["event_uid"].duplicated(keep=False)
    if dup.any():
        raise SystemExit(f"duplicate event_uid: {ev.loc[dup, 'event_uid'].tolist()}")
    ev = ev[COLS + ["batch"]].sort_values(["case_id", "start"])
    # one opened URL + verbatim quote per event (start-date evidence preferred)
    evid = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(VERIFY.glob("batch*_evidence.csv"))]
                     + [pd.read_csv(VERIFY / "financial_evidence.csv", dtype=str)], ignore_index=True)
    evid = evid[~evid["quote"].fillna("").str.startswith("[PARAPHRASE]")]
    evid["rank"] = evid["field"].map({"start": 0, "source_type": 1, "scope": 2}).fillna(3)
    first = evid.sort_values("rank").drop_duplicates("event_uid").set_index("event_uid")
    ev["evidence_url"] = ev["event_uid"].map(first["url"])
    ev["evidence_quote"] = ev["event_uid"].map(first["quote"])
    ev.to_csv(ROOT / "coding" / "events_final.csv", index=False)
    return ev


if __name__ == "__main__":
    ev = main()
    print(f"{len(ev)} events -> coding/events_final.csv")
