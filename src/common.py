"""Paths, cases and the raw-data manifest."""

from __future__ import annotations

import csv
import hashlib
import tomllib
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
FINAL = ROOT / "data" / "final"
MANIFEST = ROOT / "data" / "manifest.csv"


@dataclass(frozen=True)
class Case:
    id: str
    iso2: str
    name: str
    group: str
    pathway: str
    trigger: date
    start: date
    end: date


def load_cases(groups: set[str] | None = None) -> list[Case]:
    cfg = tomllib.loads((CONFIG / "cases.toml").read_text(encoding="utf-8"))
    pre, post = cfg["window"]["pre_months"], cfg["window"]["post_months"]
    cases = []
    for c in cfg["case"]:
        if groups and c["group"] not in groups:
            continue
        trig = pd.Timestamp(c["trigger"])
        cases.append(Case(
            id=c["id"], iso2=c["iso2"], name=c["name"], group=c["group"],
            pathway=c["pathway"], trigger=trig.date(),
            start=(trig - pd.DateOffset(months=pre)).date(),
            end=min((trig + pd.DateOffset(months=post)).date(), date.today()),
        ))
    return cases


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record(path: Path, source: str, query: str) -> None:
    """Append a raw file to data/manifest.csv (source, query, time, hash)."""
    new = not MANIFEST.exists()
    with MANIFEST.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["file", "source", "query", "downloaded_utc", "sha256"])
        w.writerow([
            path.relative_to(ROOT).as_posix(), source, query,
            datetime.now(timezone.utc).isoformat(timespec="seconds"), sha256(path),
        ])


def verify_manifest() -> list[str]:
    """Problems with data/raw against data/manifest.csv (latest entry per file):
    missing files, checksum mismatches. Raw files with no manifest entry are listed too."""
    rows: dict[str, str] = {}
    with MANIFEST.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["file"]] = r["sha256"]
    bad = []
    for rel, digest in rows.items():
        p = ROOT / rel
        if not p.exists():
            bad.append(f"missing: {rel}")
        elif sha256(p) != digest:
            bad.append(f"checksum differs: {rel}")
    known = set(rows)
    for p in RAW.rglob("*"):
        if p.is_file() and p.name != ".gitkeep" and p.relative_to(ROOT).as_posix() not in known:
            bad.append(f"not in manifest: {p.relative_to(ROOT).as_posix()}")
    return bad
