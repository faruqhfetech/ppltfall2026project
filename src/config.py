"""Load config/analysis.toml, with optional overrides."""

from __future__ import annotations

import copy
import tomllib

from src.common import CONFIG


def load(overrides: dict | None = None) -> dict:
    cfg = tomllib.loads((CONFIG / "analysis.toml").read_text(encoding="utf-8"))
    for dotted, value in (overrides or {}).items():
        node = cfg
        *path, key = dotted.split(".")
        for p in path:
            node = node[p]
        node[key] = copy.deepcopy(value)
    return cfg


def require_memo(cfg: dict, force: bool = False) -> None:
    """Guard: no signal-vs-outcome analysis on real data until memo_sent is true."""
    if not cfg.get("memo_sent") and not force:
        raise SystemExit(
            "Refusing to run on real data: the analysis-plan memo is not marked as sent.\n"
            "Send the analysis-plan memo, then set memo_sent = true in config/analysis.toml.\n"
            "(To test the event pipeline, use: python run.py events-simulate)")
