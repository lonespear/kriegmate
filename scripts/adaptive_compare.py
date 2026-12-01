"""Adaptive plans on and off: what branches, sequels and battle drills change.

Usage: python scripts/adaptive_compare.py [--n 2000] [--out runs/adaptive.json]

For each Blue COA (SBF, Maneuver) against each Red COA (Early, Late), with recon and fires on:

  1. off, Blue adapts only, Red adapts only, both adapt (the headline);
  2. each drill alone and each drill removed from the full set (an ablation);
  3. sensitivity of the full set to the notional values that matter most (displacement time,
     decision latencies, the break-contact threshold);
  4. the action / reaction / counteraction chains: how often Red reorients once Blue flanks,
     and how often an SBF shift follows a Red displacement;
  5. whether adaptation changes the ranking of the two Blue COAs.

Every arm uses the same seed, so the comparisons are common-random-number pairs (the off arm
is the calibrated engine exactly; see tests/test_adapt.py). All adaptation thresholds are
notional (sim/adapt.py).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.adapt import DOCTRINE, DRILLS, NONE                     # noqa: E402
from sim.engine import simulate                                  # noqa: E402
from sim.manifest import make_manifest, save_manifest            # noqa: E402
from sim.scenario import Scenario, ScenarioConfig                # noqa: E402
from sim.stats import paired_ci                                  # noqa: E402
from sim.terrain import demo_terrain                             # noqa: E402
from sim.units import default_params                             # noqa: E402

ARMOR = ("SBF", "Maneuver")
RED = ("Early", "Late")
SEED = [20261201]


def summary(r, base=None):
    out = dict(win=float(r.win.mean()), blue_losses=float(r.blue_losses.mean()),
               red_losses=float(r.red_losses.mean()), minutes=float(r.minutes.mean()),
               broke_contact=float(r.broke_contact.mean()) if r.broke_contact is not None else 0.0)
    if r.adapt_counts is not None:
        out["share_of_fights"] = {d: float((r.adapt_counts[d] > 0).mean()) for d in DRILLS}
    if base is not None:
        for k, a, b in (("d_win", base.win, r.win), ("d_blue_losses", base.blue_losses, r.blue_losses),
                        ("d_red_losses", base.red_losses, r.red_losses)):
            m, lo, hi = paired_ci(a, b)
            out[k] = [float(m), float(lo), float(hi)]
    return out


def chains(r):
    f = r.adapt_first
    flank, reo = f["flank"] >= 0, f["reorient"] >= 0
    disp, shift = f["displace"] >= 0, f["shift_sbf"] >= 0
    after = shift & disp & (f["displace"] < f["shift_sbf"])
    return dict(p_flank=float(flank.mean()),
                p_reorient_given_flank=float(reo[flank].mean()) if flank.any() else None,
                reorient_without_flank=int((reo & ~flank).sum()),
                p_displace=float(disp.mean()),
                p_shift_sbf=float(shift.mean()),
                p_shift_after_displace_given_shift=float(after[shift].mean()) if shift.any() else None,
                win_given_flank=float(r.win[flank].mean()) if flank.any() else None,
                win_given_flank_and_reorient=float(r.win[flank & reo].mean()) if (flank & reo).any() else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="runs/adaptive.json")
    ap.add_argument("--quick", action="store_true", help="headline and chains only")
    a = ap.parse_args()
    t = demo_terrain()
    sc = Scenario(t, ScenarioConfig())
    tabs = {armor: sc.adaptive_tables(armor) for armor in ARMOR}
    t0 = time.time()

    def run(armor, red, cfg):
        return simulate(tabs[armor], armor, True, True, red, a.n, seed=SEED, n_log=0, adapt=cfg)

    res = dict(n=a.n, seed=SEED, recon=True, fires=True, notional=DOCTRINE.as_dict(), coas={}, ranking={})
    off = {}
    for armor in ARMOR:
        for red in RED:
            key = f"{armor}/{red}"
            base = off[key] = run(armor, red, NONE)
            both = run(armor, red, DOCTRINE)
            row = dict(off=summary(base), both=summary(both, base),
                       blue_only=summary(run(armor, red, DOCTRINE.blue_only()), base),
                       red_only=summary(run(armor, red, DOCTRINE.red_only()), base),
                       chains=chains(both))
            if not a.quick:
                row["only"] = {d: summary(run(armor, red, DOCTRINE.only(d)), base) for d in DRILLS}
                row["without"] = {d: summary(run(armor, red, DOCTRINE.without(d)), base) for d in DRILLS}
                sens = {}
                for name, cfg in (("displace_s=30", DOCTRINE.__class__(displace_s=30.0)),
                                  ("displace_s=120", DOCTRINE.__class__(displace_s=120.0)),
                                  ("latency x0.5", DOCTRINE.__class__(blue_drill_s=5.0, blue_branch_s=22.5,
                                                                       red_drill_s=7.5, red_branch_s=30.0)),
                                  ("latency x2", DOCTRINE.__class__(blue_drill_s=20.0, blue_branch_s=90.0,
                                                                     red_drill_s=30.0, red_branch_s=120.0)),
                                  ("break_loss_frac=0.6", DOCTRINE.__class__(break_loss_frac=0.6))):
                    sens[name] = summary(run(armor, red, cfg), base)
                row["sensitivity"] = sens
            res["coas"][key] = row
            d = row["both"]["d_win"]
            print(f"{key:15s} win {row['off']['win']:.3f} -> {row['both']['win']:.3f}  "
                  f"d={d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]  "
                  f"blue {row['blue_only']['d_win'][0]:+.3f}  red {row['red_only']['d_win'][0]:+.3f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
    for red in RED:
        both = {armor: run(armor, red, DOCTRINE) for armor in ARMOR}
        m0 = paired_ci(off[f"SBF/{red}"].win, off[f"Maneuver/{red}"].win)
        m1 = paired_ci(both["SBF"].win, both["Maneuver"].win)
        res["ranking"][red] = dict(maneuver_minus_sbf_off=[float(x) for x in m0],
                                   maneuver_minus_sbf_adaptive=[float(x) for x in m1])
        print(f"Maneuver - SBF vs {red}: off {m0[0]:+.3f} [{m0[1]:+.3f},{m0[2]:+.3f}]  "
              f"adaptive {m1[0]:+.3f} [{m1[1]:+.3f},{m1[2]:+.3f}]")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    save_manifest(make_manifest(default_params(), SEED, t, sc.R, sc.cfg,
                                extra=dict(script="scripts/adaptive_compare.py", n=a.n, adapt=DOCTRINE.as_dict())),
                  a.out.replace(".json", "_manifest.json"))
    print(f"wrote {a.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
