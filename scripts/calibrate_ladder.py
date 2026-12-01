"""Climb the calibration ladder on a sampled terrain library and write a report.

By default the reference is synthetic: the engine itself at hidden "true" parameters. That
exercises the whole pipeline offline and lets you check that the method recovers a known truth.
Replace it with a TableReference (CSV of observed outcomes) when real reference data exists.

Usage:
  python scripts/calibrate_ladder.py --rungs 1 2 --terrains 6 --reps 300 --design 40 --waves 2
  python scripts/calibrate_ladder.py --rungs 1 2 --truth-check 20     # also test the cutoff rule
  python scripts/calibrate_ladder.py --reference data/reference.csv --rungs 1 2 3
  python scripts/calibrate_ladder.py --rungs 3 4 --resume-from runs/ladder_rung12/state.json --jobs 4
      # climb rungs 3 and 4 on top of a saved rung 1-2 run, carrying its pool up
Outputs go to runs/<timestamp>/ : state.json (best point, ranges and the pool of not-ruled-out
vectors), stability.json, coverage.json, error_trend.json, recovery.json and truth_check.json
(synthetic reference only), manifest.json, and the terrain library index. If a rung rules out
every candidate the climb stops, stopped.json names the outputs nothing could match, and the
script exits with status 2.
"""
import argparse
import datetime as dt
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.calibrate import (CUTOFF_RULES, MIN_COUNT, NoPlausibleParameters, SyntheticReference,  # noqa: E402
                           TableReference, coverage_report, error_trend, load_state,
                           run_ladder, save_state, stability_report, truth_rejection)
from sim.descriptors import TerrainLibrary, select_terrains, synthetic_design               # noqa: E402
from sim.manifest import make_manifest, save_manifest                                          # noqa: E402
from sim.units import default_params, RUNG_ROSTERS                                            # noqa: E402
from sim.vignettes import FREE, apply_theta, rung_vignettes                                   # noqa: E402

TRUE_THETA = {1: [2.5e-4, 5e-4, 0.7, 0.5], 2: [3.0, 2.5, 1.2, 1.0, 0.5, 0.45],
              3: [3.0, 1.0, 0.85, 0.5, 0.55], 4: [0.5, 5.0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rungs", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--terrains", type=int, default=6, help="candidate synthetic terrains to sample")
    ap.add_argument("--keep", type=int, default=5, help="terrains selected from the candidates")
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--design", type=int, default=40, help="parameter points per wave")
    ap.add_argument("--waves", type=int, default=2)
    ap.add_argument("--half", type=float, default=1500.0)
    ap.add_argument("--reference", default=None, help="CSV of reference outcomes; default synthetic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rule", choices=CUTOFF_RULES, default="bonferroni",
                    help="how a parameter point is ruled out (see sim/calibrate.py)")
    ap.add_argument("--alpha", type=float, default=0.05,
                    help="largest acceptable chance of ruling out the true parameters at one point")
    ap.add_argument("--disc-frac", type=float, default=0.05)
    ap.add_argument("--disc-abs", type=float, default=0.02)
    ap.add_argument("--truth-check", type=int, default=0,
                    help="synthetic reference only: evaluate the truth this many times per rung and "
                         "count how often each rule rules it out")
    ap.add_argument("--truth-only", action="store_true", help="run the truth check and stop")
    ap.add_argument("--truth-fresh-ref", action="store_true",
                    help="draw a new synthetic reference for every truth check (the marginal rate)")
    ap.add_argument("--truth-disc", choices=["both", "default", "none"], default="both",
                    help="discrepancy tolerance(s) to use in the truth check")
    ap.add_argument("--truth-first", type=int, default=0,
                    help="index of the first truth check, to split a long check across processes")
    ap.add_argument("--min-count", type=int, default=MIN_COUNT,
                    help="leave out a hit rate (or kills per hit) when a run would expect fewer than this "
                         "many hits or misses; 0 uses every output (the old behaviour)")
    ap.add_argument("--resume-from", default=None,
                    help="state.json of a lower-rung climb: carry its pool up instead of starting from the "
                         "defaults (its rungs must be the ones below --rungs, run with the same terrains and seed)")
    ap.add_argument("--jobs", type=int, default=1, help="worker processes (results do not depend on it)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    out = a.out or os.path.join("runs", dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    log_f = open(os.path.join(out, "log.txt"), "w")

    def log(msg):
        print(msg)
        log_f.write(msg + "\n")
        log_f.flush()

    # 1. terrain library sampled across the descriptor space, split train / holdout
    lib = TerrainLibrary("cache/terrains")
    specs = [dict(kind="synthetic", seed=i, half=a.half, cell=25.0, **d)
             for i, d in enumerate(synthetic_design(a.terrains, seed=a.seed))]
    terrains, descs = {}, {}
    for i, spec in enumerate(specs):
        t, d = lib.get(spec)
        terrains[f"t{i}"], descs[f"t{i}"] = t, d
        log(f"terrain t{i}: {t.name}  openness500={d.openness_500:.2f} relief={d.relief:.0f}")
    keys = list(terrains)
    train_i, hold_i = select_terrains([descs[k].vector() for k in keys], a.keep, 0.2, a.seed)
    train = {keys[i]: terrains[keys[i]] for i in train_i}
    hold = {keys[i]: terrains[keys[i]] for i in hold_i}
    log(f"training terrains {list(train)}, held out {list(hold)}")

    # 2. reference
    start = load_state(a.resume_from) if a.resume_from else None
    below = sorted({w.rung for w in start.waves}) if start else []
    if start:
        log(f"resuming from {a.resume_from}: rungs {below}, pool of {len(start.pool)} vectors")
    if a.reference:
        import pandas as pd
        reference = TableReference(pd.read_csv(a.reference))
        truth = None
    else:
        # the hidden truth covers every rung up to the top one climbed, including rungs resumed from a
        # saved state and any skipped below (a rung-4 truth check alone still uses rung 3's truth)
        all_rungs = list(range(1, max([*below, *a.rungs]) + 1))
        P_true = default_params()
        for r in all_rungs:
            P_true = apply_theta(P_true, FREE[r], TRUE_THETA[r])
        reference = SyntheticReference(P_true, n=max(900, 3 * a.reps), seed=999)
        truth = {s.name: v for r in all_rungs for s, v in zip(FREE[r], TRUE_THETA[r])}
        log("synthetic reference with hidden truth: " + json.dumps(truth))

    # 3. where the truth is known, check the cutoff rule first
    if truth and a.truth_check:
        checks = []
        for r in a.rungs:
            discs = {"both": [(a.disc_frac, a.disc_abs), (0.0, 0.0)], "default": [(a.disc_frac, a.disc_abs)],
                     "none": [(0.0, 0.0)]}[a.truth_disc]
            for df, dab in discs:
                checks.append(truth_rejection(P_true, r, train, reference, n_reps=a.reps, k=a.truth_check,
                                              seed=a.seed, half=a.half, disc_frac=df, disc_abs=dab,
                                              alpha=a.alpha, log=log, fresh_reference=a.truth_fresh_ref,
                                              min_count=a.min_count, first=a.truth_first, n_jobs=a.jobs))
        json.dump(checks, open(os.path.join(out, "truth_check.json"), "w"), indent=1)
        if a.truth_only:
            log(f"wrote {out}")
            return

    # 4. climb; a rung that rules out every candidate stops the climb
    try:
        state = run_ladder(a.rungs, train, reference, specs, n_reps=a.reps, m=a.design, waves=a.waves,
                           seed=a.seed, log=log, half=a.half, rule=a.rule, alpha=a.alpha,
                           disc_frac=a.disc_frac, disc_abs=a.disc_abs, min_count=a.min_count,
                           start=start, n_jobs=a.jobs)
    except NoPlausibleParameters as e:
        log(f"STOPPED: {e}")
        json.dump(dict(rung=e.rung, wave=e.wave, n_points=e.n_points, min_stat=e.min_stat,
                       cutoff=e.cutoff, worst_outputs=e.worst_outputs),
                  open(os.path.join(out, "stopped.json"), "w"), indent=1)
        log_f.close()
        sys.exit(2)
    save_state(state, os.path.join(out, "state.json"))

    # 5. diagnostics
    stab = stability_report(state.waves[len(start.waves) if start else 0:])
    json.dump(stab, open(os.path.join(out, "stability.json"), "w"), indent=1, default=float)
    if truth:
        log(f"Pool of {len(state.pool)} not-ruled-out vectors vs truth (range, middle 90%, prior):")
        recov = []
        for j, name in enumerate(state.names):
            col = state.pool[:, j]
            lo, hi = col.min(), col.max()
            q05, q95 = np.quantile(col, [0.05, 0.95])
            spec = next(s for r in FREE for s in FREE[r] if s.name == name)
            inside = lo <= truth[name] <= hi
            recov.append(dict(name=name, truth=truth[name], lo=float(lo), hi=float(hi), q05=float(q05),
                              q95=float(q95), prior=[spec.lo, spec.hi], inside=bool(inside),
                              unit_width=spec.value_to_unit(hi) - spec.value_to_unit(lo)))
            log(f"  {name:16s} [{lo:.4g}, {hi:.4g}]  90% [{q05:.4g}, {q95:.4g}]  prior [{spec.lo:.4g}, {spec.hi:.4g}]"
                f"  truth {truth[name]:.4g}  {'inside' if inside else 'OUTSIDE'}")
        json.dump(recov, open(os.path.join(out, "recovery.json"), "w"), indent=1)
    if hold:
        rows, cov = coverage_report(state, {r: FREE[r] for r in a.rungs}, hold,
                                    {r: rung_vignettes(r, a.half) for r in a.rungs}, reference,
                                    n_reps=a.reps, k_theta=10, seed=a.seed, log=log, min_count=a.min_count)
        json.dump(rows, open(os.path.join(out, "coverage.json"), "w"), indent=1, default=float)
        trend = error_trend(rows, descs)
        json.dump(trend, open(os.path.join(out, "error_trend.json"), "w"), indent=1, default=float)
        flagged = [t for t in trend if t["flag"]]
        log(f"error-trend flags: {len(flagged)} of {len(trend)}" + (
            " -> " + ", ".join(f"{t['metric']}~{t['descriptor']}" for t in flagged) if flagged else ""))
    t0 = next(iter(train.values()))
    save_manifest(make_manifest(state.P, a.seed, t0, RUNG_ROSTERS[a.rungs[-1]],
                                extra=dict(rungs=a.rungs, resumed_from=a.resume_from, resumed_rungs=below,
                                           reps=a.reps, design=a.design, waves=a.waves, rule=a.rule,
                                           alpha=a.alpha, disc_frac=a.disc_frac, disc_abs=a.disc_abs,
                                           terrains=lib.entries())),
                  os.path.join(out, "manifest.json"))
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
