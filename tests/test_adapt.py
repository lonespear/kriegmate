"""Adaptive plans: branches, sequels and battle drills (sim/adapt.py, the adapt path in sim/engine.py)."""
import numpy as np
import pytest

from sim.adapt import DOCTRINE, DRILLS, DRILLS_BLUE, DRILLS_RED, NONE, AdaptConfig
from sim.engine import concat_results, simulate
from sim.scenario import Scenario, ScenarioConfig
from sim.terrain import demo_terrain
from sim.units import RUNG_ROSTERS
from sim.vignettes import rung_config


@pytest.fixture(scope="module")
def scen():
    return Scenario(demo_terrain(), ScenarioConfig())


SAME = ("win", "blue_losses", "red_losses", "minutes", "cause", "blue_killed", "red_killed",
        "blue_shots", "red_shots")


@pytest.mark.parametrize("armor,red", [("SBF", "Early"), ("SBF", "Late"), ("Maneuver", "Early"), ("Maneuver", "Late")])
def test_adaptation_off_reproduces_the_planned_fight(scen, armor, red):
    """Adaptive tables with every drill off must give the calibrated engine's numbers exactly."""
    base = simulate(scen.tables(armor), armor, True, True, red, 200, seed=[3], n_log=4)
    off = simulate(scen.adaptive_tables(armor), armor, True, True, red, 200, seed=[3], n_log=4, adapt=NONE)
    for key in SAME:
        assert np.array_equal(getattr(base, key), getattr(off, key)), key
    assert np.array_equal(base.frames["xy"], off.frames["xy"])
    assert all(c.sum() == 0 for c in off.adapt_counts.values())
    assert base.adapt is None and base.adapt_counts is None


def test_alternate_routes_share_the_planned_prefix(scen):
    X, tab = scen.alt_tables("SBF"), scen.tables("SBF")
    K0 = tab["cum"].shape[1]
    assert np.array_equal(X["visR"][0, :, :K0, :, 0], tab["visR"])
    assert np.array_equal(X["xy"][0, :, :K0], tab["xy"])
    R = scen.R
    for u in range(R.nb):
        m = int(np.searchsorted(X["cum"][0, u], X["branch_s"][u], side="right"))
        assert np.array_equal(X["xy"][1, u, :m], X["xy"][0, u, :m])
        assert np.array_equal(X["visR"][1, u, :m], X["visR"][0, u, :m])
    assert (X["length"][1, R.is_inf] > X["length"][0, R.is_inf]).all()      # the flank is longer
    assert (X["length"][1, R.is_tank] > X["length"][0, R.is_tank]).all()    # SBF tanks have somewhere to shift
    assert (X["rpos"][1] != X["rpos"][0]).any(axis=1).all()                 # every Red team has an alternate
    assert np.array_equal(scen.alt_tables("Maneuver")["length"][1, R.is_tank],
                          scen.alt_tables("Maneuver")["length"][0, R.is_tank])   # no SBF to shift in Maneuver


def test_asking_for_alternates_does_not_move_the_plan():
    t = demo_terrain()
    a = Scenario(t, ScenarioConfig(), seed=3, placement_temperature=0.5)
    b = Scenario(t, ScenarioConfig(), seed=3, placement_temperature=0.5)
    a.alt_tables("SBF")
    assert np.array_equal(a.rpos, b.rpos) and a.sbf_nodes == b.sbf_nodes
    assert np.array_equal(a.tables("SBF")["visR"], b.tables("SBF")["visR"])


def test_adaptation_keeps_common_random_numbers(scen):
    """Before anyone has adapted (the first tick), the adaptive and planned runs see the same draws."""
    a = simulate(scen.tables("SBF"), "SBF", True, True, "Early", 100, seed=[11], n_log=100)
    b = simulate(scen.adaptive_tables("SBF"), "SBF", True, True, "Early", 100, seed=[11], n_log=100, adapt=DOCTRINE)
    assert np.array_equal(a.frames["red_seen"][0], b.frames["red_seen"][0])
    assert np.array_equal(a.frames["blue_seen"][0], b.frames["blue_seen"][0])


def test_every_drill_happens_somewhere(scen):
    r = simulate(scen.adaptive_tables("SBF"), "SBF", True, True, "Early", 400, seed=[1], n_log=0, adapt=DOCTRINE)
    for d in DRILLS:
        assert (r.adapt_counts[d] > 0).any(), d
        assert ((r.adapt_first[d] >= 0) == (r.adapt_counts[d] > 0)).all(), d


def test_red_reorients_only_in_answer_to_a_blue_flank(scen):
    """Action, reaction: Red's reorientation is a counter to the flank and cannot come first."""
    tab = scen.adaptive_tables("SBF")
    r = simulate(tab, "SBF", True, True, "Early", 400, seed=[1], n_log=0, adapt=DOCTRINE)
    re = r.adapt_first["reorient"] >= 0
    assert re.any()
    assert (r.adapt_first["flank"][re] >= 0).all()
    assert (r.adapt_first["reorient"][re] > r.adapt_first["flank"][re]).all()
    no_flank = simulate(tab, "SBF", True, True, "Early", 400, seed=[1], n_log=0, adapt=DOCTRINE.without("flank"))
    assert no_flank.adapt_counts["reorient"].sum() == 0


def test_a_displacing_team_does_not_fire_and_ends_on_its_alternate(scen):
    tab = scen.adaptive_tables("SBF")
    cfg = DOCTRINE.only("displace")
    r = simulate(tab, "SBF", True, True, "Early", 60, seed=[2], n_log=60, adapt=cfg)
    moves = [e for e in r.adapt_events if e[3] == "displace" and e[5] == "executed"]
    assert moves
    ticks = max(1, round(cfg.displace_s / r.tick_s))
    shots = {(e[0], e[1], e[3]) for e in r.events if e[2] == "R"}
    for t, rep, _, _, j, _ in moves:
        assert all((tt, rep, j) not in shots for tt in range(t, t + ticks))
        assert (r.frames["red_var"][t:, rep, j] == 1).all()


def test_break_contact_is_a_blue_failure_that_saves_blue(scen):
    tab = scen.adaptive_tables("SBF")
    base = simulate(tab, "SBF", True, True, "Early", 1000, seed=[1], n_log=0, adapt=NONE)
    r = simulate(tab, "SBF", True, True, "Early", 1000, seed=[1], n_log=0, adapt=DOCTRINE.only("break_contact"))
    b = r.broke_contact == 1
    assert b.any()
    assert (r.win[b] == 0).all() and (r.cause[b] == 1).all()
    assert (r.adapt_counts["break_contact"][b] == 1).all()
    assert r.blue_losses.mean() < base.blue_losses.mean()
    assert r.win.mean() <= base.win.mean()


def test_shift_sbf_only_where_there_is_an_sbf(scen):
    r = simulate(scen.adaptive_tables("Maneuver"), "Maneuver", True, True, "Early", 300, seed=[1], n_log=0,
                 adapt=DOCTRINE)
    assert r.adapt_counts["shift_sbf"].sum() == 0


def test_adapt_needs_the_alternates(scen):
    with pytest.raises(ValueError, match="adaptive_tables"):
        simulate(scen.tables("SBF"), "SBF", True, True, "Early", 10, seed=[1], adapt=DOCTRINE)


def test_config_helpers():
    assert DOCTRINE.only("flank").enabled == ("flank",)
    assert "flank" not in DOCTRINE.without("flank").enabled
    assert set(DOCTRINE.blue_only().enabled) == set(DRILLS_BLUE)
    assert set(DOCTRINE.red_only().enabled) == set(DRILLS_RED)
    assert NONE.enabled == ()
    with pytest.raises(ValueError):
        AdaptConfig().only("charge")


def test_adaptive_results_concatenate(scen):
    tab = scen.adaptive_tables("SBF")
    parts = [simulate(tab, "SBF", True, True, "Early", 40, seed=[p], n_log=2 if p == 0 else 0, adapt=DOCTRINE)
             for p in range(2)]
    c = concat_results(parts)
    assert c.n == 80 and c.broke_contact.shape == (80,)
    assert all(v.shape == (80,) for v in c.adapt_counts.values())


def test_every_rung_runs_adaptive():
    t = demo_terrain()
    for rung, R in RUNG_ROSTERS.items():
        sc = Scenario(t, rung_config(rung, t.half), R, seed=1, placement_temperature=0.5)
        for armor in ("SBF", "Maneuver"):
            r = simulate(sc.adaptive_tables(armor), armor, bool(R.is_scout.any()), rung >= 3, "Early", 40,
                         seed=[rung], n_log=2, adapt=DOCTRINE)
            assert r.cause.shape == (40,) and set(np.unique(r.cause)) <= {0, 1, 2}
