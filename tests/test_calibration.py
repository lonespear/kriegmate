"""Terrain descriptors, DOE/metamodel, and history-matching tests (kept small to run fast)."""
import numpy as np
import pytest

from sim.calibrate import SyntheticReference, coverage_report, history_match, stability_report
from sim.descriptors import TerrainLibrary, describe, select_terrains, synthetic_design
from sim.doe import design, fit_metamodel, sobol_indices
from sim.terrain import synthetic_terrain
from sim.units import default_params
from sim.vignettes import FREE, ParamSpec, apply_theta, metrics_of, run_vignette, rung_vignettes


def test_descriptors_track_terrain():
    open_t = synthetic_terrain(half=1200, building_density=0.0005, forest_share=0.02, relief=5, seed=1)
    closed = synthetic_terrain(half=1200, building_density=0.02, forest_share=0.3, relief=80, seed=1)
    d_open, d_closed = describe(open_t), describe(closed)
    assert d_open.openness_500 > d_closed.openness_500
    assert d_closed.forest_share > d_open.forest_share and d_closed.relief > d_open.relief


def test_design_and_selection_split():
    design_pts = synthetic_design(8, seed=0)
    assert len(design_pts) == 8 and all(0.0005 <= d["building_density"] <= 0.02 for d in design_pts)
    vecs = [np.r_[d["building_density"], d["forest_share"], d["relief"], d["road_density"]] for d in design_pts]
    train, hold = select_terrains(vecs, 6, 0.2, seed=0)
    assert len(hold) >= 1 and not set(train) & set(hold)


def test_terrain_library_caches(tmp_path):
    lib = TerrainLibrary(str(tmp_path))
    spec = dict(kind="synthetic", seed=0, half=800.0, cell=25.0, building_density=0.005, forest_share=0.1, relief=20.0)
    t1, d1 = lib.get(spec)
    t2, d2 = lib.get(spec)
    assert np.array_equal(t1.surface, t2.surface) and d1 == d2 and len(lib.entries()) == 1


def test_param_spec_roundtrip_and_apply():
    s = ParamSpec("k_det", 0.4, 2.5, True)
    assert abs(s.value_to_unit(s.unit_to_value(0.3)) - 0.3) < 1e-9
    P = apply_theta(default_params(), FREE[1], [3e-4, 5e-4, 0.66, 0.44])
    assert P["theta0"][0] == 3e-4 and P["PK"][0, 4] == 0.66 and P["PK"][4, 0] == 0.44
    assert default_params()["PK"][0, 4] != 0.66          # apply_theta copies


def test_vignette_metrics_shape():
    t = synthetic_terrain(half=1500.0, seed=0)
    r = run_vignette(t, rung_vignettes(2)[0], default_params(), 90, seed=1)
    m = metrics_of(r)
    assert 0 <= m["p_win"] <= 1 and np.isfinite(m["blue_loss_frac"]) and r.n_plans == 3


def test_history_match_keeps_truth_and_shrinks():
    t = synthetic_terrain(half=1500.0, seed=0)
    specs = FREE[1]
    truth = [2.5e-4, 5e-4, 0.7, 0.5]
    ref = SyntheticReference(apply_theta(default_params(), specs, truth), n=600, seed=9)
    waves = history_match(1, specs, default_params(), {"t": t}, rung_vignettes(1), ref,
                          n_reps=150, m=16, waves=2, seed=2, log=lambda *_: None)
    box = waves[-1].nroy_box
    assert all(lo <= v <= hi for (lo, hi), v in zip(box, truth))
    unit_vol = np.prod([(s.value_to_unit(hi) - s.value_to_unit(lo)) for s, (lo, hi) in zip(specs, box)])
    assert unit_vol < 0.9
    rows = stability_report(waves)
    assert len(rows) == len(specs)


def test_metamodel_and_sobol_on_known_function():
    specs = [ParamSpec("a", 0, 1), ParamSpec("b", 0, 1), ParamSpec("c", 0, 1)]
    U, X = design(specs, 60, seed=1)
    y = 3 * U[:, 0] + 0.1 * U[:, 1] + 0.0 * U[:, 2]       # only 'a' matters
    mm = fit_metamodel(U, y, np.full(len(y), 1e-6))
    si = sobol_indices(mm, 3, N=1024)
    assert si["ST"][0] > 0.9 and si["ST"][2] < 0.05


# ---------------------------------------------------------------- cutoff rule, ladder carry-over, stop
def test_cutoff_rule_controls_false_rejection_of_the_truth():
    """At the true parameters each implausibility is about |N(0, 1)|. With 72 outputs the old rule
    (max > 3) rules the truth out about 18% of the time; both new rules hold it near 5%, and the
    Bonferroni rule still does when outputs come in identical pairs (as p_win and blue_loss_frac
    do in the duel)."""
    from sim.calibrate import implausibility_cutoff, rule_statistic
    assert implausibility_cutoff(72, "max3") == (1, 3.0)
    k, c = implausibility_cutoff(72, "bonferroni")
    assert k == 1 and 3.35 < c < 3.45
    assert implausibility_cutoff(72, "kth") == (2, 3.0)
    assert implausibility_cutoff(10, "bonferroni") == (1, 3.0)      # never stricter than 3 sigma
    rng = np.random.default_rng(0)
    Z = np.abs(rng.standard_normal((20000, 72)))
    rate = {r: np.mean([not rule_statistic(z, r)[2] for z in Z]) for r in ("max3", "bonferroni", "kth")}
    assert 0.15 < rate["max3"] < 0.21
    assert rate["bonferroni"] <= 0.055 and rate["kth"] <= 0.055
    Zd = np.repeat(Z[:, :36], 2, axis=1)                                  # 36 duplicated pairs
    assert np.mean([not rule_statistic(z, "bonferroni")[2] for z in Zd]) <= 0.055


class _ImpossibleReference:
    """A reference no parameter setting can reach (a win rate above 1)."""
    def outcomes(self, terrain_key, terrain, vig):
        return {"p_win": 1.5}, {"p_win": 1e-6}


def test_empty_nroy_stops_the_climb_and_names_the_output():
    import pytest
    from sim.calibrate import NoPlausibleParameters
    t = synthetic_terrain(half=1500.0, seed=0)
    with pytest.raises(NoPlausibleParameters) as e:
        history_match(1, FREE[1], default_params(), {"t": t}, rung_vignettes(1), _ImpossibleReference(),
                      n_reps=40, m=4, waves=2, seed=0, log=lambda *_: None)
    assert e.value.rung == 1 and e.value.wave == 1
    assert e.value.worst_outputs[0]["metric"] == "p_win"


class _VagueReference:
    """A reference every parameter setting matches (huge variance), to test the bookkeeping."""
    def outcomes(self, terrain_key, terrain, vig):
        return {"minutes": 10.0}, {"minutes": 1e6}


def test_lower_rung_pool_is_carried_up_not_a_single_point():
    from sim.calibrate import pool_from_waves
    t = synthetic_terrain(half=1500.0, seed=0)
    lower_names = [s.name for s in FREE[1]]
    lower = np.array([[2.0e-4, 4e-4, 0.6, 0.4], [6.0e-4, 1e-3, 0.8, 0.7]])
    ws = history_match(2, FREE[2], default_params(), {"t": t}, rung_vignettes(2)[:1], _VagueReference(),
                       n_reps=20, m=6, waves=1, seed=3, log=lambda *_: None, carry=(lower_names, lower))
    w = ws[0]
    assert w.nroy.all() and w.lower.shape == (6, 4)
    assert all(any(np.array_equal(r, row) for row in lower) for r in w.lower)
    assert len({tuple(r) for r in w.lower}) == 2                          # both lower rows were used
    names, pool, stats = pool_from_waves(ws, lower_names, FREE[2])
    assert names == lower_names + [s.name for s in FREE[2]] and pool.shape == (6, 10)
    assert np.array_equal(pool[:, :4], w.lower) and np.array_equal(pool[:, 4:], w.thetas)


def test_run_vignette_accepts_sequence_seeds():
    """History matching now seeds each run with (seed, wave, point) entropy, so points in different
    waves can never share a seed; an int seed still gives the same runs as before."""
    t = synthetic_terrain(half=1500.0, seed=0)
    vig = rung_vignettes(1)[0]
    a = run_vignette(t, vig, default_params(), 60, seed=5)
    b = run_vignette(t, vig, default_params(), 60, seed=[5])
    c = run_vignette(t, vig, default_params(), 60, seed=[5, 0, 0])
    assert np.array_equal(a.win, b.win) and not np.array_equal(a.minutes, c.minutes)


def test_truth_check_can_draw_a_fresh_reference_each_time():
    """The truth check scores the true parameters against the reference. With one fixed reference
    draw the rate it measures is conditional on that draw; fresh_reference draws a new synthetic
    reference for every check, which is the rate alpha refers to."""
    from sim.calibrate import SyntheticReference, truth_rejection
    t = {"t": synthetic_terrain(half=1500.0, seed=0)}
    ref = SyntheticReference(default_params(), n=60, seed=5, n_plans=1)
    seen = []

    class Spy(SyntheticReference):
        def outcomes(self, *a):
            z, zv = super().outcomes(*a)
            seen.append((tuple(np.atleast_1d(self.seed)), z.get("p_win")))
            return z, zv

    spy = Spy(ref.P, n=ref.n, seed=ref.seed, n_plans=ref.n_plans)
    out = truth_rejection(spy.P, 1, t, spy, n_reps=40, k=2, n_plans=1, disc_frac=0.0, disc_abs=0.0,
                          log=lambda *_: None, fresh_reference=True)
    assert out["fresh_reference"] and out["n_outputs"] > 0
    assert len({s for s, _ in seen}) == 3      # the original draw, then one new one per check


def test_minimum_count_screen_drops_hit_rates_with_too_few_hits_or_misses():
    """A hit rate whose run would expect only a handful of hits, or a handful of misses, is left out
    of the match: its delta-method variance is not trustworthy there. The set of outputs is fixed
    by the reference and n_reps, not by the candidate."""
    from sim.calibrate import _reference_outcomes, screened_out
    from sim.vignettes import RATIO_METRICS
    # 0.06 shots per replication at a 14% hit rate: 300 reps expect 2.5 hits -> dropped
    counts = {"blue_hit_gt1000": (0.0084, 0.06), "blue_hit_lt500": (2.6, 6.2),
              "red_hit_gt1000": (0.166, 0.175),     # 95% hits: only 2.7 misses expected -> dropped
              "blue_kill_per_hit": (0.9, 1.6)}      # kills and hits both plentiful -> kept
    drop = screened_out(counts, 300, 10)
    assert set(drop) == {"blue_hit_gt1000", "red_hit_gt1000"}
    assert screened_out(counts, 300, 0) == {}
    assert set(screened_out(counts, 3000, 10)) == set()       # ten times the runs: all usable
    assert all(m in RATIO_METRICS for m in drop)

    t = {"t": synthetic_terrain(half=1500.0, seed=0)}
    ref = SyntheticReference(default_params(), n=60, seed=5, n_plans=1)
    vigs = rung_vignettes(1)
    full = _reference_outcomes(t, vigs, ref)
    few = _reference_outcomes(t, vigs, ref, n_reps=40, min_count=10)
    z_full, z_few = full["t", vigs[0]][0], few["t", vigs[0]][0]
    expect = {m for m in screened_out(ref.counts("t", t["t"], vigs[0]), 40, 10) if np.isfinite(z_full[m])}
    assert set(z_full) - set(z_few) == set(expect)
    assert "p_win" in z_few                     # non-ratio outputs are never screened


def test_points_give_the_same_numbers_in_parallel():
    """Each candidate (and each fresh reference in the truth check) has its own seed, so running them
    in worker processes changes the wall-clock time and nothing else."""
    from sim.calibrate import SyntheticReference, truth_rejection
    t = {"t": synthetic_terrain(half=1500.0, seed=0)}
    ref = SyntheticReference(default_params(), n=40, seed=5, n_plans=1)
    kw = dict(n_reps=30, k=3, n_plans=1, disc_frac=0.0, disc_abs=0.0, log=lambda *_: None, fresh_reference=True)
    one = truth_rejection(ref.P, 1, t, ref, n_jobs=1, **kw)
    two = truth_rejection(ref.P, 1, t, ref, n_jobs=2, **kw)
    assert one["mean_I2"] == two["mean_I2"] and one["rejected"] == two["rejected"]
    ws1 = history_match(1, FREE[1], default_params(), t, rung_vignettes(1), _VagueReference(), n_reps=20, m=4,
                        waves=1, seed=3, log=lambda *_: None, n_jobs=1)
    ws2 = history_match(1, FREE[1], default_params(), t, rung_vignettes(1), _VagueReference(), n_reps=20, m=4,
                        waves=1, seed=3, log=lambda *_: None, n_jobs=2)
    for key in ws1[0].per_output:
        assert np.array_equal(ws1[0].per_output[key], ws2[0].per_output[key])


def test_ladder_resumes_from_a_saved_state(tmp_path):
    """Rungs 3 and 4 climb on top of a saved rung 1-2 run: the saved pool is carried up, so every
    rung-3 candidate runs with a saved lower-rung row, and the new pool has every column."""
    from sim.calibrate import LadderState, load_state, run_ladder, save_state
    names = [s.name for r in (1, 2) for s in FREE[r]]
    pool = np.array([[2.5e-4, 5e-4, 0.7, 0.5, 3.0, 2.5, 1.2, 1.0, 0.5, 0.45],
                     [3.0e-4, 6e-4, 0.6, 0.6, 2.0, 2.0, 1.0, 1.5, 0.4, 0.5]])
    P = apply_theta(default_params(), FREE[1] + FREE[2], pool[0])
    path = tmp_path / "state.json"
    save_state(LadderState(P=P, names=names, pool=pool,
                           fixed={n: (float(pool[:, j].min()), float(pool[:, j].max())) for j, n in enumerate(names)}),
               str(path))
    st = load_state(str(path))
    assert st.names == names and np.allclose(st.pool, pool)
    assert np.allclose(st.P["theta0"], P["theta0"]) and np.allclose(st.P["PK"], P["PK"])
    assert type(st.P["bp_blue"]) is type(default_params()["bp_blue"])
    t = {"t": synthetic_terrain(half=1500.0, seed=0)}
    new = run_ladder([3], t, _VagueReference(), None, n_reps=20, m=4, waves=1, seed=1, log=lambda *_: None,
                     start=st)
    assert new.names == names + [s.name for s in FREE[3]] and new.pool.shape == (4, 15)
    assert all(any(np.allclose(r[:10], row) for row in pool) for r in new.pool)


def test_rung5_implausibility_and_pool_summary():
    """Rung 5 scores the aggregate engine's loss fractions against the entity engine's with the same
    implausibility as the ladder, and reports the not-ruled-out multipliers as ranges."""
    from scripts.rung5_calibrate import SPECS, implausibilities, summarize_pool
    ref = [dict(att_loss=(0.40, 0.0001), def_loss=(0.30, 0.0001))]
    out = [dict(att_loss=(0.42, 0.0003), def_loss=(0.30, 0.0003))]
    Is = implausibilities(out, ref)
    assert abs(Is[0, "att_loss"] - 0.02 / np.sqrt(0.0004)) < 1e-12 and Is[0, "def_loss"] == 0.0
    with_disc = implausibilities(out, ref, disc_frac=0.05, disc_abs=0.02)
    assert with_disc[0, "att_loss"] < Is[0, "att_loss"]
    pool = np.array([[0.5, 2.0], [0.8, 2.5], [0.6, 1.5]])
    rows = summarize_pool(pool, truth=(0.7, 3.0))
    assert [r["name"] for r in rows] == [s.name for s in SPECS]
    assert rows[0]["inside"] and not rows[1]["inside"] and rows[0]["lo"] == 0.5 and rows[1]["hi"] == 2.5


def test_rung5_stops_and_names_the_gap_when_no_pair_fits(monkeypatch):
    """If no pair of multipliers matches every case, rung 5 stops and says which case and output it
    missed, instead of returning a box that looks like an answer (same rule as the ladder)."""
    import scripts.rung5_calibrate as r5
    ref = [dict(p_win=(0.5, 1e-4), att_loss=(0.40, 1e-4), def_loss=(0.40, 1e-4), minutes=(5.0, 0.01))] * 2

    def fake_jobs(fn, jobs, cs, reps, n_jobs):     # case 0 matches, case 1 is 0.3 off whatever the pair
        return [[dict(p_win=(0.5, 1e-4), att_loss=(0.40, 1e-4), def_loss=(0.40, 1e-4), minutes=(5.0, 0.01)),
                 dict(p_win=(0.5, 1e-4), att_loss=(0.40, 1e-4), def_loss=(0.70, 1e-4), minutes=(5.0, 0.01))]
                for _ in jobs]
    monkeypatch.setattr(r5, "run_jobs", fake_jobs)
    with pytest.raises(r5.Rung5Stopped) as e:
        r5.history_match([None, None], ref, reps=10, m=5, waves=2, seed=0, n_jobs=1, disc_frac=0.05, disc_abs=0.02,
                         log=lambda *_: None)
    info = e.value.info
    assert info["wave"] == 1 and info["min_stat"] > info["cutoff"]
    assert info["worst_outputs"][0]["case"] == 1 and info["worst_outputs"][0]["metric"] == "def_loss"
    assert abs(info["gaps_at_best"]["def_loss"][1] - 0.3) < 1e-12 and info["gaps_at_best"]["def_loss"][0] == 0.0
