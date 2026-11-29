"""Synthetic rung-1 data sources: provenance, freezing, and each generator's mechanics."""
import json
import os
import re

import numpy as np
import pandas as pd
import pytest

from sim.calibrate import TableReference
from sim.sources import curves, frozen, hifi, instrumented
from sim.sources.registry import GROUNDING, markdown_table
from sim.terrain import demo_terrain
from sim.units import default_params
from sim.vignettes import FREE, apply_theta

ALL = {"curves": curves.PARAMS, "hifi": hifi.PARAMS, "instrumented": instrumented.PARAMS}
TRUTH = [2.5e-4, 5e-4, 0.7, 0.5]


def test_every_parameter_is_documented_and_labelled():
    for params in ALL.values():
        names = [p.name for p in params]
        assert len(names) == len(set(names))
        for p in params:
            assert p.grounding in GROUNDING and p.source and p.reasoning, p.name
            assert "pending" not in p.source.lower(), p.name
            if p.grounding == "cited":
                assert p.source != "none", p.name


def test_hit_and_kill_truths_are_the_ladder_truth_in_every_source():
    for params in (curves.PARAMS, hifi.PARAMS):
        v = {p.name: p for p in params}
        for spec, t in zip(FREE[1], TRUTH):
            assert v[spec.name].value == t and v[spec.name].grounding == "repo"


def test_docs_tables_are_current():
    text = open(os.path.join(os.path.dirname(frozen.DATA_DIR), "docs", "synthetic-sources.md")).read()
    for key, params in ALL.items():
        block = re.search(rf"<!-- params:{key} -->\n(.*?)\n<!-- /params -->", text, re.S)
        assert block and block.group(1) == markdown_table(params), f"run make_synthetic_sources.py --docs ({key})"


def test_frozen_sources_hash(monkeypatch):
    manifest = json.load(open(os.path.join(frozen.SOURCE_DIR, "manifest.json")))
    assert manifest["sha256"] == frozen.FROZEN
    assert manifest["params_hash"] == frozen.params_hashes(), "parameters changed; regenerate the sources"
    for name in frozen.FROZEN:
        assert len(frozen.load(name)) > 0
    monkeypatch.setitem(frozen.FROZEN, "curves_pk.csv", "0" * 64)
    with pytest.raises(ValueError):
        frozen.load("curves_pk.csv")


def test_frozen_sources_match_the_generators():
    """The generators still make the committed files, up to the six significant digits stored."""
    fresh = frozen.build()
    for name, df in fresh.items():
        old = frozen.load(name)
        new = pd.read_csv(pd.io.common.BytesIO(frozen.to_bytes(df)))
        assert list(old.columns) == list(new.columns) and len(old) == len(new), name
        for c in old.columns:
            if pd.api.types.is_numeric_dtype(old[c]):
                assert np.allclose(old[c], new[c], rtol=1e-5, atol=1e-9, equal_nan=True), (name, c)
            else:
                assert (old[c].astype(str) == new[c].astype(str)).all(), (name, c)


def test_each_reference_matches_the_rung1_vignette():
    vig, t = frozen.vignette(), demo_terrain()
    for src in ("curves", "hifi", "instrumented"):
        ref = frozen.reference(src)
        assert isinstance(ref, TableReference)
        z, zv = ref.outcomes(frozen.TERRAIN_KEY, t, vig)
        assert z and set(z) == set(zv) and all(np.isfinite(list(z.values()))) and all(x > 0 for x in zv.values())
    assert set(frozen.reference("curves").outcomes(frozen.TERRAIN_KEY, t, vig)[0]) == {
        "blue_kill_per_hit", "red_kill_per_hit"}


# ---------------------------------------------------------------- source 1
def test_marginal_curve_integrates_the_bias():
    rng = np.random.default_rng(0)
    R, th, A, share = 1500.0, 5e-4, 1.0, 0.3
    b = rng.normal(0, th * np.sqrt(share), (200_000, 2))
    e = b + rng.normal(0, th * np.sqrt(1 - share), (200_000, 2))
    mc = (np.abs(R * e) <= np.sqrt(A) / 2).all(1).mean()
    assert abs(mc - curves.true_hit_curve(R, th, A, share)) < 0.005
    assert np.isclose(curves.true_hit_curve(R, th, A, share, bias=(0, 0)),
                      (2 * __import__("scipy").stats.norm.cdf(np.sqrt(A) / 2 / (R * th * np.sqrt(1 - share))) - 1) ** 2)


def test_hit_curves_separate_truth_from_wrong_aim():
    c = frozen.load("curves_hit.csv")
    at_truth = curves.curve_implausibility(apply_theta(default_params(), FREE[1], TRUTH), c)
    swapped = curves.curve_implausibility(apply_theta(default_params(), FREE[1], [5e-4, 2.5e-4, .7, .5]), c)
    assert max(at_truth.values()) < 3 < max(swapped.values())
    # the engine's form is not the curve's form, so even the truth does not fit exactly
    assert max(at_truth.values()) > 0.5


# ---------------------------------------------------------------- source 2
def test_acquire_transfer_function():
    N = np.array([0.0, 0.75, 1.5, 7.5])
    p = hifi.acquire_pinf(N, 0.75, 2.7, 0.7)
    assert p[0] == 0 and np.isclose(p[1], 0.5) and p[3] > 0.999
    x = 2.0
    assert np.isclose(p[2], x ** (2.7 + 0.7 * x) / (1 + x ** (2.7 + 0.7 * x)))


@pytest.fixture(scope="module")
def hifi_runs():
    return frozen.load("hifi_runs.csv"), frozen.load("hifi_shots.csv")


def test_hifi_recovers_its_own_kill_truth_and_is_consistent(hifi_runs):
    runs, shots = hifi_runs
    ref = frozen.load("hifi_reference.csv").iloc[0]
    for m, t in (("blue_kill_per_hit", 0.7), ("red_kill_per_hit", 0.5)):
        assert abs(ref[m] - t) < 4 * np.sqrt(ref[f"{m}_var"])
    assert (runs.win <= runs.red_lost).all() and ((runs.blue_lost + runs.red_lost) >= 1).all()
    # shot log and per-duel counts agree, and nobody fires after the duel ends
    n_shots = shots.groupby(["plan", "rep", "side"]).size()
    blue = runs.set_index(["plan", "rep"])[[c for c in runs if c.startswith("blue_shots_")]].sum(1)
    assert (n_shots.xs("blue", level="side") == blue[blue > 0]).all()
    end = runs.set_index(["plan", "rep"]).minutes * 60
    assert (shots.t_s.to_numpy() < end.loc[list(zip(shots.plan, shots.rep))].to_numpy() + 1e-9).all()
    # detection happens inside the start range, and detection precedes each side's first shot
    assert runs.range_detect_blue_m.max() <= 900 + 1e-6
    first = shots.groupby(["plan", "rep", "side"]).t_s.min().unstack()
    det = runs.set_index(["plan", "rep"])
    ok = first.blue.dropna().index
    assert (first.blue.loc[ok] >= det.loc[ok, "t_detect_blue_s"]).all()


def test_missile_is_lost_when_its_gunner_dies():
    """With a very slow missile the tank usually kills the gunner first; every red kill must then
    land before the AT team is killed."""
    vig = frozen.vignette()
    params = tuple(p if p.name != "missile_speed" else type(p)(**{**p.__dict__, "value": 10.0}) for p in hifi.PARAMS)
    runs, shots = hifi.generate({"d": demo_terrain()}, vig, n_per_plan=300, n_plans=1, seed=3, params=params)
    fast, _ = hifi.generate({"d": demo_terrain()}, vig, n_per_plan=300, n_plans=1, seed=3)
    assert runs.blue_lost.mean() < fast.blue_lost.mean()
    kills = shots[(shots.side == "red") & (shots.kill == 1)]
    dead_red = runs[runs.red_lost == 1].set_index("rep").minutes * 60
    for rep, t in zip(kills.rep, kills.t_s):
        if rep in dead_red.index:
            assert t <= dead_red[rep]


def test_hifi_is_deterministic():
    vig = frozen.vignette()
    a, _ = hifi.generate({"d": demo_terrain()}, vig, n_per_plan=50, n_plans=1, seed=7)
    b, _ = hifi.generate({"d": demo_terrain()}, vig, n_per_plan=50, n_plans=1, seed=7)
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------- source 3
def test_instrumented_record_is_lossy_and_biased_as_designed():
    vig, t = frozen.vignette(), {"demo25": demo_terrain()}
    ev, ex, latent = instrumented.generate(t, vig, seed=frozen.SEEDS["instrumented"])
    assert len(ex) < len(latent)
    v = {p.name: p.value for p in instrumented.PARAMS}
    for side, key in (("blue", "p_paired_tank"), ("red", "p_paired_at")):
        frac = ev[ev.shooter_side == side].range_m.notna().mean()
        n = (ev.shooter_side == side).sum()
        assert abs(frac - v[key]) < 4 * np.sqrt(v[key] * (1 - v[key]) / n)
    assert (ev.t_s % v["time_quantum"] == 0).all()
    # recorded hits are a subset of latent ones, so kill per hit from the record runs high
    rec = instrumented.summarize(ev, ex, vig).iloc[0]
    lat = hifi.summarize(latent[latent.exercise_id.isin(ex.exercise_id)], vig).iloc[0]
    assert rec.blue_kill_per_hit >= lat.blue_kill_per_hit
    # registration makes the training duel less lethal per shot than the hi-fi duel (combat)
    hi = frozen.load("hifi_reference.csv").iloc[0]
    assert lat.blue_hit_500_1000 < hi.blue_hit_500_1000
