"""Saved results resolve in the numbers registry; the event pipeline runs end to end on simulated data."""

import copy

import numpy as np

from src.events import load, pipeline, simulate
from src.report import numbers


def test_every_registered_number_resolves():
    bad = []
    for x in numbers.registry():
        try:
            x.get()
        except Exception as e:  # noqa: BLE001
            bad.append(f"{x.id}: {e}")
    assert not bad, bad


def test_event_pipeline_smoke(cfg):
    c = copy.deepcopy(cfg)
    c["events"].update(bootstrap=20, permutations=20, placebo_draws=3)
    rng = np.random.default_rng(3)
    ms, ev, _ = simulate.make_dataset(rng, dict(resp=0.3, fin=0.3, fin_restr=0.3, antic=0.2, pers=0.1))
    sets = load.split(ev, c)
    res = pipeline.analyze(ms, ev, sets["q13"], c, seed=1, q4=sets["q4"])
    for k in ["q1", "q2", "q3", "q4", "q4_cells"]:
        assert len(res[k])
    r = res["q1"]
    assert r.loc[(r["group"] == "all") & (r["measure"] == "index"), "est"].iloc[0] > 0
