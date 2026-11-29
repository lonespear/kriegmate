"""Cell-size convergence of the COA comparison, across several terrains.

The question this answers: does the grid cell size change the *ranking* of the two armor COAs
(support-by-fire vs mounted maneuver), or only the level of P(win)? The single-terrain sweep in
scripts/convergence.py showed that 25 m and 12.5 m cells give different P(win); this script
carries the sweep to 6.25 m and 3.125 m, on the demo ground and on other synthetic ground built
with the same generator, and runs the paired SBF-vs-Maneuver comparison at every cell size.

Each (terrain, cell size) runs both COAs with the same seeds (common random numbers) and reports
P(win) for each and the paired difference with its 95% interval. Two placement modes:
  --plans 0   the deterministic best-scored plan, as in scripts/headline.py
  --plans k   k plans with sampled placement (--temperature, default 0.5), the same k plan seeds at every
              cell size; replications are split evenly across plans. This averages over which
              of several equally good cells each unit gets, so it measures the COA effect rather
              than the effect of one particular firing position.
  --sample both   (default with --plans k) Red's positions are sampled too, so the average is
                  also over Red plans.
  --sample blue   Red keeps its deterministic best-scored defense; only Blue's support-by-fire
                  and observation-post cells are sampled. This is the headline's question (this
                  defense, which COA) averaged over equally good Blue firing positions.
  --pin       (with --plans 0) place every unit at the world positions the deterministic plan
              chose on the coarsest grid, snapped to the nearest cell of each finer grid. Placement
              then no longer changes with the cell size, so what is left is line of sight and
              routing resolution.

Usage: python scripts/cell_size.py [--terrains 4 11 12 13 14 15] [--cells 25 12.5 6.25 3.125]
                                   [--reps 2000] [--plans 8] [--sample both|blue] [--pin] [--jobs 4]
                                   [--out runs/cell_size.json]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.engine import TICK_DEFAULT, concat_results, simulate      # noqa: E402
from sim.manifest import make_manifest, save_manifest               # noqa: E402
from sim.scenario import Scenario, ScenarioConfig                   # noqa: E402
from sim.stats import paired_ci, wilson                             # noqa: E402
from sim.terrain import DEMO_SEED, demo_terrain, terrain_hash       # noqa: E402
from sim.units import default_params                                # noqa: E402


def blue_sampled(t, cfg, p, temperature=0.5):
    """Red's deterministic defense (seed 0, no temperature), then Blue's SBF and OP cells drawn
    again with plan seed p and the given temperature."""
    sc = Scenario(t, cfg)
    sc.rng, sc.temperature = np.random.default_rng([p, 1]), float(temperature)
    sc._place_sbf_op()
    sc._unit_cache, sc._tables = {}, {}
    return sc


def pinned(t, cfg, ref):
    """A scenario on terrain t with Red, SBF and OP at the world positions of scenario ref."""
    import sim.scenario as S
    sc = Scenario(t, cfg)
    nodes = np.array([sc._snap(x, y, sc.icost) for x, y in ref.rpos])
    cls = t.cls.ravel()
    sc.red_nodes = nodes
    sc.rpos = np.c_[sc.cx[nodes], sc.cy[nodes]]
    sc.r_building = cls[nodes] == S.BUILDING
    sc.r_conceal = S.CONCEAL[cls][nodes]
    sc.r_eye = S.EYE_RED + S.BUILDING_FLOOR * sc.r_building
    sc.r_heights = S.RED_HEIGHTS[None, :] + S.BUILDING_FLOOR * sc.r_building[:, None]
    sc.sbf_nodes = [sc._snap(*ref._xy(n), sc.vcost, reach=sc.dv) for n in ref.sbf_nodes]
    sc.op_nodes = [sc._snap(*ref._xy(n), sc.icost, reach=sc.di) for n in ref.op_nodes]
    sc._unit_cache, sc._tables = {}, {}
    return sc


def one(job):
    tseed, cell, reps, plans, tick, seed, sample, temp, pin = job
    t = demo_terrain(cell=cell, seed=tseed)
    cfg = ScenarioConfig()
    ref = Scenario(demo_terrain(cell=pin, seed=tseed), cfg) if pin else None
    res = {}
    plan_seeds = [None] if plans == 0 else list(range(plans))
    per = reps if plans == 0 else max(1, reps // plans)
    roster = None
    for armor in ("SBF", "Maneuver"):
        out = []
        for p in plan_seeds:
            if p is None:
                sc = pinned(t, cfg, ref) if pin else Scenario(t, cfg)
            elif sample == "blue":
                sc = blue_sampled(t, cfg, p, temp)
            else:
                sc = Scenario(t, cfg, seed=p, placement_temperature=temp)
            tab = sc.tables(armor)
            roster = tab["roster"]
            out.append(simulate(tab, armor, True, True, "Late", per,
                                seed=[seed] if p is None else [seed, p], tick_s=tick, n_log=0))
        res[armor] = concat_results(out)
    row = dict(terrain_seed=tseed, cell_m=cell, plans=plans, sample=sample if plans else "none",
               pinned_to_cell=pin,
               temperature=temp if plans else 0.0,
               tick_s=tick, reps=int(res["SBF"].n),
               surface_hash=terrain_hash(t)[:12])
    for armor in ("SBF", "Maneuver"):
        r = res[armor]
        lo, hi = wilson(r.win.sum(), r.n)
        row[armor] = dict(p_win=float(r.win.mean()), lo=float(lo), hi=float(hi))
    d, dlo, dhi = paired_ci(res["Maneuver"].win, res["SBF"].win)
    row["diff"] = dict(est=float(d), lo=float(dlo), hi=float(dhi),
                       se=float((dhi - dlo) / 3.92))
    m = make_manifest(default_params(), [seed], t, roster, scenario_cfg=cfg,
                      extra=dict(terrain_seed=tseed, cell=cell, plans=plans, sample=sample, temperature=temp,
                                 pinned_to_cell=pin, tick_s=tick))
    return row, m


def summarize(rows, cells):
    """Per terrain, how far the paired difference moves between the coarsest and finest cells.
    Rows at different cell sizes use different grids, so they are treated as independent."""
    out = []
    for ts in sorted({r["terrain_seed"] for r in rows}):
        by = {r["cell_m"]: r for r in rows if r["terrain_seed"] == ts}
        a, b = by[max(cells)], by[min(cells)]
        dd = b["diff"]["est"] - a["diff"]["est"]
        se = np.hypot(a["diff"]["se"], b["diff"]["se"])
        out.append(dict(terrain_seed=ts, coarse=max(cells), fine=min(cells),
                        level_shift_sbf=b["SBF"]["p_win"] - a["SBF"]["p_win"],
                        diff_shift=float(dd), diff_shift_lo=float(dd - 1.96 * se),
                        diff_shift_hi=float(dd + 1.96 * se),
                        signs=[int(np.sign(by[c]["diff"]["est"])) for c in cells],
                        excludes_zero=[bool(by[c]["diff"]["lo"] > 0 or by[c]["diff"]["hi"] < 0) for c in cells]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--terrains", type=int, nargs="+", default=[DEMO_SEED, 11, 12, 13, 14, 15])
    ap.add_argument("--cells", type=float, nargs="+", default=[25.0, 12.5, 6.25, 3.125])
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--plans", type=int, default=8)
    ap.add_argument("--sample", choices=["both", "blue"], default="both")
    ap.add_argument("--temperature", type=float, default=0.5,
                    help="Gumbel scale on placement scores (scores run about 0 to 1.2); 0.05 keeps "
                         "picks among cells within about 0.1 of the best score")
    ap.add_argument("--pin", action="store_true",
                    help="with --plans 0: hold every unit at the coarsest grid's world positions")
    ap.add_argument("--tick", type=float, default=TICK_DEFAULT)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default="runs/cell_size.json")
    a = ap.parse_args()
    if a.pin and a.plans:
        ap.error("--pin goes with --plans 0")
    pin = max(a.cells) if a.pin else None
    jobs = [(ts, c, a.reps, a.plans, a.tick, a.seed, a.sample, a.temperature, pin)
            for ts in a.terrains for c in a.cells]
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            results = list(ex.map(one, jobs))
    else:
        results = [one(j) for j in jobs]
    rows = [r for r, _ in results]
    for r in rows:
        print(f"terrain {r['terrain_seed']:3d}  cell {r['cell_m']:6.3f} m  SBF {r['SBF']['p_win']:.3f}  "
              f"Maneuver {r['Maneuver']['p_win']:.3f}  SBF-Man {r['diff']['est']:+.3f} "
              f"[{r['diff']['lo']:+.3f}, {r['diff']['hi']:+.3f}]")
    summ = summarize(rows, a.cells)
    for s in summ:
        print(f"terrain {s['terrain_seed']:3d}: {s['coarse']:g} m -> {s['fine']:g} m moves SBF P(win) "
              f"{s['level_shift_sbf']:+.3f} and the SBF advantage {s['diff_shift']:+.3f} "
              f"[{s['diff_shift_lo']:+.3f}, {s['diff_shift_hi']:+.3f}]; signs by cell {s['signs']}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(args=vars(a), rows=rows, summary=summ), open(a.out, "w"), indent=1, default=str)
    mpath = os.path.splitext(a.out)[0] + "_manifest.json"
    save_manifest(dict(script="scripts/cell_size.py", args=vars(a), per_run=[m for _, m in results]), mpath)
    print(f"wrote {a.out} and {mpath}")


if __name__ == "__main__":
    main()
