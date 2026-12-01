"""Why a rung's parameters are or are not identified: swing each free parameter from the bottom
to the top of its prior, with everything else at the synthetic truth, and report how far each
outcome moves in every vignette, in standard errors.

A parameter whose full-prior swing moves no outcome by much more than two standard errors cannot be
pinned down by history matching at that replication count, however many waves are run: the
outcomes do not depend on it strongly enough. The fix is a vignette where it matters, or more
replications, not a tighter cutoff.

Usage: python scripts/rung_sensitivity.py --rung 4 --reps 600 --out runs/ladder_rung34/sensitivity_rung4.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.calibrate_ladder import TRUE_THETA                                          # noqa: E402
from sim.descriptors import TerrainLibrary, synthetic_design                             # noqa: E402
from sim.manifest import make_manifest, save_manifest                                    # noqa: E402
from sim.units import RUNG_ROSTERS, default_params                                       # noqa: E402
from sim.vignettes import FREE, apply_theta, metric_vars, metrics_of, run_vignette, rung_vignettes  # noqa: E402

OUTCOMES = ("p_win", "blue_loss_frac", "red_loss_frac", "minutes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", type=int, required=True)
    ap.add_argument("--reps", type=int, default=600)
    ap.add_argument("--terrain", type=int, default=0, help="index of the ladder's synthetic terrain (t0 by default)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lib = TerrainLibrary("cache/terrains")
    spec = dict(kind="synthetic", seed=a.terrain, half=1500.0, cell=25.0,
                **synthetic_design(6, seed=0)[a.terrain])
    t, _ = lib.get(spec)
    P = default_params()
    for r in range(1, a.rung + 1):
        P = apply_theta(P, FREE[r], TRUE_THETA[r])
    rows = []
    for s in FREE[a.rung]:
        for vig in rung_vignettes(a.rung):
            out = []
            for v in (s.lo, s.hi):
                res = run_vignette(t, vig, apply_theta(P, [s], [v]), a.reps, seed=[a.seed])  # same seed: paired
                out.append((metrics_of(res), metric_vars(res)))
            (lo, lov), (hi, hiv) = out
            row = dict(param=s.name, lo=s.lo, hi=s.hi, vignette=f"{vig.armor}/R{int(vig.recon)}F{int(vig.fires)}/{vig.red_coa}")
            for m in OUTCOMES:
                row[m] = dict(change=float(hi[m] - lo[m]), z=float((hi[m] - lo[m]) / np.sqrt(lov[m] + hiv[m])))
            rows.append(row)
            print(f"{s.name:16s} {row['vignette']:22s} " + "  ".join(
                f"{m} {row[m]['change']:+.3f} (z {row[m]['z']:+.1f})" for m in OUTCOMES), flush=True)
    summary = {s.name: max(abs(r[m]["z"]) for r in rows if r["param"] == s.name for m in OUTCOMES)
               for s in FREE[a.rung]}
    print("largest |z| over vignettes and outcomes: " + ", ".join(f"{k} {v:.1f}" for k, v in summary.items()))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(rung=a.rung, reps=a.reps, terrain=a.terrain, rows=rows, max_abs_z=summary,
                   note="z treats the two runs as independent; they share a seed, so it is conservative"),
              open(a.out, "w"), indent=1)
    save_manifest(make_manifest(P, a.seed, t, RUNG_ROSTERS[a.rung], extra=dict(script="scripts/rung_sensitivity.py",
                                                                              args=vars(a))),
                  a.out.replace(".json", "_manifest.json"))


if __name__ == "__main__":
    main()
