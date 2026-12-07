"""How many platforms is proficiency worth?

BrigadeSim takes two things about a brigade besides its template: strength (how many platforms it
brings) and proficiency (how well its crews and staff use them). This script measures one against
the other. It asks: a full-strength U.S. brigade at proficiency e fights like a fully proficient
brigade at what strength?

Why it matters. A caller that tracks a unit's training has to turn it into something a fight
model understands. The textbook answer is Lanchester's square law: fighting
strength is each shooter's effectiveness times the square of how many there are, so crews that are
e times as effective are worth e**0.5 as many platforms. That is an assumption about a simple
duel. This script gets kriegmate's own answer, with detection, fire missions, terrain and decisions
in it.

Method. For each case (an adversary and a posture):
  1. the baseline curve: the outcome at full proficiency for strengths 1.0 down to 0.5;
  2. the outcome at full strength for proficiencies below 1;
  3. for each proficiency, the strength on the baseline curve that gives the same outcome. That
     is its platform equivalent, s*;
  4. the power p in s* = e**p, fitted through all the proficiencies of the case.
Two yardsticks are used, because one can saturate: the margin (adversary loss share minus U.S. loss
share) and the share of fights the U.S. wins. Every point uses the same seeds, and the interval on
p comes from resampling the repetitions, the same ones at every point of a case.

Everything in kriegmate is notional and verified, not validated. This is a property of the model.

Usage: python scripts/proficiency_equivalence.py --reps 48 --out runs/proficiency_equivalence.json
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

POSTURES = {                      # (U.S. brigades, adversary brigades, who attacks)
    "attack": (2, 1, "US"),
    "defend": (1, 1, "ADV"),
    "defend_outnumbered": (1, 2, "ADV"),
}
STRENGTHS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
PROFICIENCIES = [0.85, 0.7, 0.55, 0.4]


def run_point(a):
    adv, posture, strength, prof, reps, seed, terrain_seed = a
    from sim.brigade import BrigadeSim, synthetic_brigade_terrain
    from sim.nations import NATIONS
    us_n, adv_n, attacker = POSTURES[posture]
    t = synthetic_brigade_terrain(seed=terrain_seed)
    if attacker == "US":
        sim = BrigadeSim(t, NATIONS["US"], NATIONS[adv], "two_up", "forward", att_bdes=us_n, def_bdes=adv_n,
                         att_strength=strength, att_proficiency=prof)
    else:
        sim = BrigadeSim(t, NATIONS[adv], NATIONS["US"], "two_up", "forward", att_bdes=adv_n, def_bdes=us_n,
                         def_strength=strength, def_proficiency=prof)
    r = sim.run(reps, seed=seed, n_log=0)
    us_att = attacker == "US"
    win = (r.win if us_att else 1 - r.win).astype(float)
    us_loss = r.att_loss_frac() if us_att else r.def_loss_frac()
    adv_loss = r.def_loss_frac() if us_att else r.att_loss_frac()
    return dict(adversary=adv, posture=posture, strength=strength, proficiency=prof,
                win=[float(x) for x in win], us_loss=[float(x) for x in us_loss], adv_loss=[float(x) for x in adv_loss])


def monotone_up(y):
    """Pool adjacent violators: the closest non-decreasing sequence to y."""
    blocks = [[v, 1] for v in y]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0] + 1e-12:
            v = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / (blocks[i][1] + blocks[i + 1][1])
            blocks[i:i + 2] = [[v, blocks[i][1] + blocks[i + 1][1]]]
            i = max(i - 1, 0)
        else:
            i += 1
    out = []
    for v, n in blocks:
        out += [v] * n
    return np.array(out)


def equivalent_strength(s_grid, y_base, y):
    """The strength at which the baseline curve (made monotone) equals y. Clipped to the grid."""
    order = np.argsort(s_grid)
    s, yb = np.array(s_grid, float)[order], monotone_up(np.array(y_base, float)[order])
    if y >= yb[-1]:
        return float(s[-1])
    if y <= yb[0]:
        return float(s[0])
    k = int(np.searchsorted(yb, y, side="right")) - 1
    k = min(max(k, 0), len(s) - 2)
    while k < len(s) - 2 and yb[k + 1] == yb[k]:
        k += 1
    if yb[k + 1] == yb[k]:
        return float(s[k])
    return float(s[k] + (y - yb[k]) / (yb[k + 1] - yb[k]) * (s[k + 1] - s[k]))


def fit_power(e, s_star):
    """Least squares through the origin of log s* on log e."""
    le, ls = np.log(np.array(e, float)), np.log(np.maximum(np.array(s_star, float), 1e-6))
    return float((le * ls).sum() / (le * le).sum())


def summarize(points, idx=None):
    """points: {(strength, proficiency): dict of per-repetition arrays}. idx resamples the repetitions."""
    def stat(p, key):
        v = np.array(p[key], float)
        return float((v if idx is None else v[idx]).mean())
    base = sorted(k for k in points if k[1] == 1.0)
    s_grid = [k[0] for k in base]
    out = {}
    for name, f in (("margin", lambda p: stat(p, "adv_loss") - stat(p, "us_loss")), ("win", lambda p: stat(p, "win"))):
        yb = [f(points[k]) for k in base]
        profs = sorted((k[1] for k in points if k[0] == 1.0 and k[1] < 1.0), reverse=True)
        s_star = [equivalent_strength(s_grid, yb, f(points[(1.0, e)])) for e in profs]
        out[name] = dict(baseline=dict(zip([str(s) for s in s_grid], yb)), at_proficiency={str(e): f(points[(1.0, e)]) for e in profs},
                         equivalent_strength=dict(zip([str(e) for e in profs], s_star)), power=fit_power(profs, s_star))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cases", nargs="*", default=["RU:defend", "RU:attack", "CN:defend"],
                    help="adversary:posture pairs; postures are " + ", ".join(POSTURES))
    ap.add_argument("--reps", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--terrain-seed", type=int, default=1)
    ap.add_argument("--boot", type=int, default=400)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--out", default="runs/proficiency_equivalence.json")
    a = ap.parse_args()
    from sim.manifest import code_version

    cases = [tuple(c.split(":")) for c in a.cases]
    jobs = [(adv, post, s, 1.0, a.reps, a.seed, a.terrain_seed) for adv, post in cases for s in STRENGTHS]
    jobs += [(adv, post, 1.0, e, a.reps, a.seed, a.terrain_seed) for adv, post in cases for e in PROFICIENCIES]
    print(len(jobs), "points,", a.reps, "repetitions each", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(run_point, jobs)):
            rows.append(r)
            if (i + 1) % 5 == 0:
                print(i + 1, "of", len(jobs), flush=True)

    rng = np.random.default_rng(a.seed + 1)
    result, pooled = {}, {"margin": ([], []), "win": ([], [])}
    for adv, post in cases:
        pts = {(r["strength"], r["proficiency"]): r for r in rows if r["adversary"] == adv and r["posture"] == post}
        est = summarize(pts)
        boots = [summarize(pts, rng.integers(0, a.reps, a.reps)) for _ in range(a.boot)]
        for name in est:
            ps = np.array([b[name]["power"] for b in boots])
            est[name]["power_interval_90"] = [float(np.percentile(ps, 5)), float(np.percentile(ps, 95))]
            for e, s in est[name]["equivalent_strength"].items():
                pooled[name][0].append(float(e))
                pooled[name][1].append(s)
        result[adv + ":" + post] = est

    out = dict(
        what="A full-strength U.S. armored brigade at proficiency e fights like a fully proficient one at strength s*. "
             "power is p in s* = e**p. Lanchester's square law would give 0.5; his linear law 1.",
        status="Verified, not validated. Every parameter is notional. Not for operational use.",
        code_version=code_version(), reps=a.reps, seed=a.seed, terrain="synthetic_brigade_terrain(seed=%d)" % a.terrain_seed,
        strengths=STRENGTHS, proficiencies=PROFICIENCIES,
        proficiency_reaches="aimed fire rate, fire mission delay, detection and acquisition, decision latency",
        cases=result,
        pooled_power={name: fit_power(*pooled[name]) for name in pooled},
    )
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)

    for case, est in result.items():
        print("\n" + case)
        for name in ("margin", "win"):
            e = est[name]
            print("  by " + name + ": baseline " + ", ".join(f"{s}: {v:.3f}" for s, v in e["baseline"].items()))
            print("    proficiency -> same as strength: " + ", ".join(f"{k} -> {v:.2f}" for k, v in e["equivalent_strength"].items())
                  + f"   power {e['power']:.2f} (90% interval {e['power_interval_90'][0]:.2f} to {e['power_interval_90'][1]:.2f})")
    print("\npooled power: " + ", ".join(f"{k} {v:.2f}" for k, v in out["pooled_power"].items()) + "   (square law 0.50, linear law 1.00)")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
