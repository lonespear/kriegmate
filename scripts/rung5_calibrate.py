"""Rung 5: calibrate the aggregate engine against the entity engine on company fights.

The aggregate (brigade) engine has two multipliers on its direct-fire kill rates: attacker ->
defender (kill_scale_att) and defender -> attacker (kill_scale_def). Rung 5 history-matches them
the same way the ladder matches the entity engine's parameters: the reference is the entity
engine's mean loss fractions on the same company fight (one company team vs one AT platoon,
several synthetic terrains, two nation pairings), each candidate pair of multipliers is run in the
aggregate engine, and a pair is ruled out when its implausibilities fail the Bonferroni cutoff
(sim.calibrate). Waves shrink the box; every not-ruled-out pair is kept, so the correction comes
with a range instead of one number. P(win) and duration are reported as residuals, not matched.

Before the multipliers mean anything the method is checked where the answer is known (as rungs
1-4 are): the reference is the aggregate engine itself at hidden multipliers, and
  - recovery: the hidden pair must lie inside the not-ruled-out pairs;
  - truth check: the hidden pair is scored K times against fresh reference draws, with no
    discrepancy term, and the cutoff should rule it out about 5% of the time.

Writes runs/rung5/ (log, waves, pool, recovery, truth check, residuals, manifest) and
data/aggregation_correction.json, which BrigadeSim loads by default. If a wave of the entity fit
rules out every pair, the script writes runs/rung5/stopped.json (the best pair, its worst outputs
and its gap on every case), leaves the correction file as it was, and exits with status 2.

Usage:
  python scripts/rung5_calibrate.py --jobs 4                         # all three steps
  python scripts/rung5_calibrate.py --steps truth --truth-check 100  # one step
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.aggregation_check import company_forces                                  # noqa: E402
from sim.brigade import CORRECTION_PATH, BrigadeSim, brigade_terrain_from            # noqa: E402
from sim.calibrate import _box_sample, rule_statistic                                 # noqa: E402
from sim.engine import simulate                                                       # noqa: E402
from sim.manifest import make_manifest, save_manifest                                 # noqa: E402
from sim.nations import NATIONS, entity_params                                        # noqa: E402
from sim.scenario import Scenario, ScenarioConfig                                     # noqa: E402
from sim.terrain import synthetic_terrain                                             # noqa: E402
from sim.units import COMPANY                                                         # noqa: E402
from sim.vignettes import ParamSpec                                                   # noqa: E402

PAIRS = [("US", "RU"), ("CN", "IR")]
SPECS = [ParamSpec("kill_scale_att", 0.2, 5.0, True), ParamSpec("kill_scale_def", 0.2, 5.0, True)]
MATCHED = ("att_loss", "def_loss")        # what the multipliers are fitted to
REPORTED = ("p_win", "att_loss", "def_loss", "minutes")
TRUE_SCALE = (0.7, 2.0)                   # hidden multipliers for the synthetic-truth checks (notional)


def _mv(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(x.var(ddof=1) / len(x))


def company_terrains(n_terrains):
    return [synthetic_terrain(half=2000.0, cell=25.0, seed=4 + k, building_density=[0.003, 0.001, 0.008][k % 3],
                              forest_share=[0.07, 0.03, 0.15][k % 3], relief=[30, 15, 60][k % 3])
            for k in range(n_terrains)]


def cases(n_terrains, ref_reps, seed, log=print):
    """Entity-engine references (means and Monte Carlo variances) and the matching aggregate set-ups."""
    out = []
    cfg = ScenarioConfig()
    for k, t in enumerate(company_terrains(n_terrains)):
        sc = Scenario(t, cfg, COMPANY, seed=0)
        tab = sc.tables("Maneuver")
        bt = brigade_terrain_from(t)
        for a, d in PAIRS:
            att, dfn = NATIONS[a], NATIONS[d]
            e = simulate(tab, "Maneuver", True, False, "Early", ref_reps, seed=[seed, k], P=entity_params(att, dfn),
                         n_log=0)
            plans = {0: dict(pos=np.array([[-cfg.start_dist, 0.0]]), wps=[[np.array([0.0, 0.0])]]),
                     1: dict(pos=np.array([[float(sc.rpos[:, 0].mean()), float(sc.rpos[:, 1].mean())]]), wps=[[]])}
            ref = dict(p_win=_mv(e.win), att_loss=_mv(e.blue_losses / 10), def_loss=_mv(e.red_losses / 10),
                       minutes=_mv(e.minutes))
            out.append(dict(name=f"t{k}/{a}-{d}", terrain=bt, att=a, dfn=d, plans=plans,
                            max_minutes=cfg.max_minutes, ref=ref))
            log(f"  entity reference {out[-1]['name']}: " + ", ".join(f"{m} {v[0]:.3f}" for m, v in ref.items()))
    return out


def aggregate(case, scale, reps, seed):
    """Aggregate engine on one case: {metric: (mean, Monte Carlo variance of the mean)}."""
    att, dfn = NATIONS[case["att"]], NATIONS[case["dfn"]]
    sim = BrigadeSim(case["terrain"], att, dfn, forces=company_forces(att, dfn), plans=case["plans"],
                     objective=(0.0, 0.0), objective_companies=1, objective_radius=300.0,
                     max_minutes=case["max_minutes"], kill_scale=tuple(scale))
    g = sim.run(reps, seed=seed, n_log=0)
    return dict(p_win=_mv(g.win), att_loss=_mv(g.att_losses[:, :4].sum(1) / 16.0), def_loss=_mv(g.def_loss_frac()),
                minutes=_mv(g.minutes))


def implausibilities(out, ref, metrics=MATCHED, disc_frac=0.0, disc_abs=0.0):
    """I per (case, metric): |aggregate - reference| / sqrt(Var_mc + Var_ref + discrepancy^2)."""
    Is = {}
    for c, (o, r) in enumerate(zip(out, ref)):
        for m in metrics:
            disc = (disc_frac * abs(r[m][0]) + (disc_abs if m != "minutes" else 5 * disc_abs)) ** 2
            Is[c, m] = abs(o[m][0] - r[m][0]) / np.sqrt(o[m][1] + r[m][1] + disc)
    return Is


# ---- workers: each job is one parameter pair over every case (own seeds, so results do not depend on n_jobs)
_W = {}


def _init(cs, reps):
    _W.update(cs=cs, reps=reps)


def _eval(job):
    scale, seed = job
    return [aggregate(c, scale, _W["reps"], [*seed, j]) for j, c in enumerate(_W["cs"])]


def _ref_job(job):
    scale, seed, reps = job
    return [aggregate(c, scale, reps, [*seed, j]) for j, c in enumerate(_W["cs"])]


def run_jobs(fn, jobs, cs, reps, n_jobs):
    if n_jobs <= 1:
        _init(cs, reps)
        return [fn(j) for j in jobs]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=n_jobs, initializer=_init, initargs=(cs, reps)) as ex:
        return list(ex.map(fn, jobs))


class Rung5Stopped(Exception):
    """Every candidate in a wave was ruled out; carries what the best candidate missed."""

    def __init__(self, info):
        super().__init__(f"rung 5 wave {info['wave']}: every candidate ruled out (smallest statistic "
                         f"{info['min_stat']:.2f} vs cutoff {info['cutoff']:.2f})")
        self.info = info


def history_match(cs, ref, *, reps, m, waves, seed, n_jobs, disc_frac, disc_abs, alpha=0.05, log=print):
    """Waves of history matching over the two multipliers. Returns (waves, pool rows, pool stats)."""
    box = np.array([[0.0, 1.0]] * len(SPECS))
    out, pool, stats = [], [], []
    for w in range(waves):
        U = _box_sample(box, m, [seed, 5, w])
        thetas = np.array([[s.unit_to_value(u) for s, u in zip(SPECS, row)] for row in U])
        res = run_jobs(_eval, [(tuple(th), [seed, 5, w, i]) for i, th in enumerate(thetas)], cs, reps, n_jobs)
        st, cut, ok = np.zeros(m), np.zeros(m), np.zeros(m, bool)
        for i, o in enumerate(res):
            st[i], cut[i], ok[i] = rule_statistic(implausibilities(o, ref, MATCHED, disc_frac, disc_abs).values(),
                                                  "bonferroni", alpha)
        if not ok.any():
            b = int(np.argmin(st))
            Ib = implausibilities(res[b], ref, MATCHED, disc_frac, disc_abs)
            raise Rung5Stopped(dict(
                wave=w + 1, n_points=m, min_stat=float(st[b]), cutoff=float(np.median(cut)),
                disc_frac=disc_frac, disc_abs=disc_abs, best=[float(v) for v in thetas[b]],
                worst_outputs=[dict(case=c, metric=k, I=float(v)) for (c, k), v in
                               sorted(Ib.items(), key=lambda kv: -kv[1])[:4]],
                gaps_at_best={m_: [float(o[m_][0] - r[m_][0]) for o, r in zip(res[b], ref)] for m_ in REPORTED},
                stat_by_point=[dict(scale=[float(v) for v in th], stat=float(s_)) for th, s_ in zip(thetas, st)]))
        Un = U[ok]
        lo, hi = Un.min(0), Un.max(0)
        width = np.maximum(hi - lo, 0.05)
        centre = (lo + hi) / 2
        new_box = np.c_[np.clip(centre - width / 2, 0, 1), np.clip(centre + width / 2, 0, 1)]
        nat = [[s.unit_to_value(a), s.unit_to_value(b)] for s, (a, b) in zip(SPECS, new_box)]
        out.append(dict(wave=w + 1, n_nroy=int(ok.sum()), m=m, cutoff=float(np.median(cut)), min_stat=float(st.min()),
                        nroy_box=nat, unit_volume=float(np.prod(new_box[:, 1] - new_box[:, 0]))))
        log(f"  wave {w + 1}: {ok.sum()}/{m} not ruled out (Bonferroni cutoff {np.median(cut):.2f}), min statistic "
            f"{st.min():.2f}, box " + ", ".join(f"{s.name} [{a:.3f}, {b:.3f}]" for s, (a, b) in zip(SPECS, nat)))
        pool += [list(th) for th in thetas[ok]]
        stats += list(st[ok])
        box = new_box
    return out, np.array(pool), np.array(stats)


def summarize_pool(pool, truth=None):
    rows = []
    for j, s in enumerate(SPECS):
        col = pool[:, j]
        q05, q50, q95 = np.quantile(col, [0.05, 0.5, 0.95])
        r = dict(name=s.name, lo=float(col.min()), hi=float(col.max()), q05=float(q05), median=float(q50),
                 q95=float(q95), prior=[s.lo, s.hi],
                 unit_width=s.value_to_unit(col.max()) - s.value_to_unit(col.min()))
        if truth is not None:
            r.update(truth=truth[j], inside=bool(col.min() <= truth[j] <= col.max()))
        rows.append(r)
    return rows


def write_manifest(a, t0, stopped=False):
    t = company_terrains(1)[0]
    save_manifest(make_manifest(entity_params(NATIONS["US"], NATIONS["RU"]), a.seed, t, COMPANY,
                                extra=dict(script="scripts/rung5_calibrate.py", args=vars(a), true_scale=TRUE_SCALE,
                                           pairs=PAIRS, stopped=stopped, minutes=round((time.time() - t0) / 60, 1))),
                  os.path.join(a.out_dir, "manifest.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--terrains", type=int, default=3)
    ap.add_argument("--reps", type=int, default=300, help="aggregate replications per case per candidate")
    ap.add_argument("--ref-reps", type=int, default=900, help="replications behind each reference value")
    ap.add_argument("--design", type=int, default=40, help="candidate pairs per wave")
    ap.add_argument("--waves", type=int, default=3)
    ap.add_argument("--truth-check", type=int, default=100, help="checks of the hidden synthetic truth")
    ap.add_argument("--disc-frac", type=float, default=0.05, help="discrepancy tolerance for the entity fit")
    ap.add_argument("--disc-abs", type=float, default=0.02)
    ap.add_argument("--steps", nargs="+", default=["recovery", "truth", "entity"],
                    choices=["recovery", "truth", "entity"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out-dir", default="runs/rung5")
    ap.add_argument("--correction", default=CORRECTION_PATH, help="where to write the fitted correction")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    log_f = open(os.path.join(a.out_dir, "log.txt"), "a")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    t0 = time.time()
    log(f"rung 5: {a.terrains} terrains x {len(PAIRS)} pairings; {a.reps} replications per candidate, "
        f"reference {a.ref_reps}; steps {a.steps}")
    cs = cases(a.terrains, a.ref_reps, a.seed, log)
    results = {}

    # synthetic truth: the aggregate engine itself at hidden multipliers
    if "recovery" in a.steps or "truth" in a.steps:
        log(f"synthetic truth: kill_scale = {TRUE_SCALE}")
        syn_ref = run_jobs(_ref_job, [(TRUE_SCALE, [a.seed, 7, 0], a.ref_reps)], cs, a.reps, 1)[0]
    if "recovery" in a.steps:
        log("recovery: history match against the synthetic truth (no discrepancy term)")
        waves, pool, stats = history_match(cs, syn_ref, reps=a.reps, m=a.design, waves=a.waves, seed=a.seed,
                                           n_jobs=a.jobs, disc_frac=0.0, disc_abs=0.0, log=log)
        rec = summarize_pool(pool, TRUE_SCALE)
        for r in rec:
            log(f"  {r['name']}: [{r['lo']:.3f}, {r['hi']:.3f}], middle 90% [{r['q05']:.3f}, {r['q95']:.3f}], "
                f"truth {r['truth']} {'inside' if r['inside'] else 'OUTSIDE'}")
        results["recovery"] = dict(truth=TRUE_SCALE, waves=waves, pool=pool.tolist(), params=rec)
        json.dump(results["recovery"], open(os.path.join(a.out_dir, "recovery.json"), "w"), indent=1)
    if "truth" in a.steps:
        k = a.truth_check
        log(f"truth check: hidden pair scored {k} times, fresh reference each time, no discrepancy")
        refs = run_jobs(_ref_job, [(TRUE_SCALE, [a.seed, 7, 1, j], a.ref_reps) for j in range(k)], cs, a.reps, a.jobs)
        runs = run_jobs(_eval, [(TRUE_SCALE, [a.seed, 8, j]) for j in range(k)], cs, a.reps, a.jobs)
        I2, rej, over3 = [], 0, {}
        for o, r in zip(runs, refs):
            Is = implausibilities(o, r)
            I2 += [v * v for v in Is.values()]
            rej += not rule_statistic(Is.values(), "bonferroni", 0.05)[2]
            for (c, m), v in Is.items():
                if v > 3:
                    over3[m] = over3.get(m, 0) + 1
        n_out = len(cs) * len(MATCHED)
        tc = dict(k=k, n_outputs=n_out, mean_I2=float(np.mean(I2)), rejected=rej, rate=rej / k, over_3_by_metric=over3,
                  cutoff=rule_statistic([0.0] * n_out, "bonferroni", 0.05)[1])
        log(f"  {n_out} outputs, mean I^2 = {tc['mean_I2']:.2f}; truth ruled out {rej}/{k} (Bonferroni, alpha 0.05)")
        results["truth_check"] = tc
        json.dump(tc, open(os.path.join(a.out_dir, "truth_check.json"), "w"), indent=1)
    if "entity" in a.steps:
        ref = [c["ref"] for c in cs]
        raw = run_jobs(_eval, [((1.0, 1.0), [a.seed, 6, 0])], cs, a.reps, 1)[0]
        log("raw gaps (aggregate - entity, kill_scale 1, 1): " + ", ".join(
            f"{m} {np.mean([o[m][0] - r[m][0] for o, r in zip(raw, ref)]):+.3f}" for m in REPORTED))
        log(f"entity fit: history match against the entity engine (discrepancy {a.disc_frac} x ref + {a.disc_abs})")
        try:
            waves, pool, stats = history_match(cs, ref, reps=a.reps, m=a.design, waves=a.waves, seed=a.seed + 1,
                                               n_jobs=a.jobs, disc_frac=a.disc_frac, disc_abs=a.disc_abs, log=log)
        except Rung5Stopped as e:
            # no pair of multipliers matches every case: record why, keep the shipped correction, stop
            info = dict(e.info, cases=[c["name"] for c in cs],
                        reference={c["name"]: {m: r[m][0] for m in REPORTED} for c, r in zip(cs, ref)},
                        raw_gaps={m: float(np.mean([o[m][0] - r[m][0] for o, r in zip(raw, ref)])) for m in REPORTED})
            # how the correction already shipped does, case by case (fresh seed, reference-size runs)
            if os.path.exists(a.correction):
                old = json.load(open(a.correction))
                pair = (old["kill_scale_att"], old["kill_scale_def"])
                sh = run_jobs(_eval, [(pair, [a.seed, 6, 2])], cs, a.ref_reps, 1)[0]
                info["shipped"] = dict(kill_scale=list(pair), stat=float(rule_statistic(
                    implausibilities(sh, ref, MATCHED, a.disc_frac, a.disc_abs).values(), "bonferroni", 0.05)[0]),
                    gaps={m: [float(o[m][0] - r[m][0]) for o, r in zip(sh, ref)] for m in REPORTED},
                    mean_gaps={m: float(np.mean([o[m][0] - r[m][0] for o, r in zip(sh, ref)])) for m in REPORTED})
            log(f"STOPPED: {e}; best pair kill_scale_att {info['best'][0]:.3f}, kill_scale_def {info['best'][1]:.3f}")
            for m in MATCHED:
                log(f"  {m} gap at that pair by case (aggregate - entity): " + ", ".join(
                    f"{n} {g:+.3f}" for n, g in zip(info["cases"], info["gaps_at_best"][m])))
            if "shipped" in info:
                sh = info["shipped"]
                log(f"  shipped correction {sh['kill_scale'][0]:.3f}, {sh['kill_scale'][1]:.3f}: statistic {sh['stat']:.2f}; "
                    + "; ".join(f"{m} mean gap {sh['mean_gaps'][m]:+.3f}, by case " + ", ".join(
                        f"{g:+.3f}" for g in sh["gaps"][m]) for m in MATCHED))
            log(f"{a.correction} left unchanged")
            json.dump(info, open(os.path.join(a.out_dir, "stopped.json"), "w"), indent=1)
            write_manifest(a, t0, stopped=True)
            log_f.close()
            sys.exit(2)
        best = pool[int(np.argmin(stats))]
        fit = summarize_pool(pool)
        # residuals at the best pair, with a fresh seed and more replications
        at = run_jobs(_eval, [(tuple(best), [a.seed, 6, 1])], cs, a.ref_reps, 1)[0]
        resid = {m: dict(mean=float(np.mean([o[m][0] - r[m][0] for o, r in zip(at, ref)])),
                         per_case={c["name"]: float(o[m][0] - r[m][0]) for c, o, r in zip(cs, at, ref)})
                 for m in REPORTED}
        log(f"fitted pair (smallest rule statistic): kill_scale_att {best[0]:.3f}, kill_scale_def {best[1]:.3f}")
        for r in fit:
            log(f"  {r['name']}: not ruled out [{r['lo']:.3f}, {r['hi']:.3f}], middle 90% [{r['q05']:.3f}, {r['q95']:.3f}]")
        log("residual gaps at the fitted pair (aggregate - entity): "
            + ", ".join(f"{m} {v['mean']:+.3f}" for m, v in resid.items()))
        results["entity"] = dict(waves=waves, pool=pool.tolist(), stats=stats.tolist(), params=fit,
                                 best=best.tolist(), residual_gaps=resid,
                                 raw_gaps={m: float(np.mean([o[m][0] - r[m][0] for o, r in zip(raw, ref)]))
                                           for m in REPORTED})
        json.dump(results["entity"], open(os.path.join(a.out_dir, "entity_fit.json"), "w"), indent=1)
        os.makedirs(os.path.dirname(a.correction), exist_ok=True)
        json.dump(dict(kill_scale_att=float(best[0]), kill_scale_def=float(best[1]),
                       not_ruled_out={r["name"]: [r["lo"], r["hi"]] for r in fit},
                       middle_90={r["name"]: [r["q05"], r["q95"]] for r in fit},
                       residual_gaps={m: v["mean"] for m, v in resid.items()},
                       method="history matching (Bonferroni, alpha 0.05) on attacker and defender loss fractions",
                       terrains=a.terrains, reps=a.reps, ref_reps=a.ref_reps, pairs=PAIRS,
                       disc_frac=a.disc_frac, disc_abs=a.disc_abs, run=a.out_dir),
                  open(a.correction, "w"), indent=1)
        log(f"wrote {a.correction}")
    write_manifest(a, t0)
    log(f"done in {(time.time() - t0) / 60:.1f} min; wrote {a.out_dir}")


if __name__ == "__main__":
    main()
