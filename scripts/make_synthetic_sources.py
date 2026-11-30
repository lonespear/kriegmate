"""Regenerate the synthetic rung-1 data sources, freeze them, and optionally test rung 1 on them.

Usage:
  python scripts/make_synthetic_sources.py              # rewrite data/synthetic_rung1/, print hashes
  python scripts/make_synthetic_sources.py --docs       # also refresh the parameter tables in
                                                         # docs/synthetic-sources.md
  python scripts/make_synthetic_sources.py --rung1 --out runs/synthetic_rung1
      # history-match rung 1 against each frozen source on the demo ground and report what is
      # not ruled out (does not rewrite the data)
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.calibrate import TableReference, history_match                       # noqa: E402
from sim.manifest import code_version, dirty_source                            # noqa: E402
from sim.sources import curves, frozen, hifi, instrumented                    # noqa: E402
from sim.sources.registry import markdown_table                                # noqa: E402
from sim.terrain import demo_terrain, terrain_hash                             # noqa: E402
from sim.units import default_params                                           # noqa: E402
from sim.vignettes import FREE                                                 # noqa: E402

DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs",
                    "synthetic-sources.md")
TABLES = {"curves": curves.PARAMS, "hifi": hifi.PARAMS, "instrumented": instrumented.PARAMS}


def refresh_docs():
    text = open(DOCS).read()
    for key, params in TABLES.items():
        pat = re.compile(rf"(<!-- params:{key} -->\n)(?:(?!<!-- /params -->).)*(<!-- /params -->)", re.S)
        text, n = pat.subn(lambda m: m.group(1) + markdown_table(params) + "\n" + m.group(2), text)
        if n != 1:
            raise SystemExit(f"docs/synthetic-sources.md has no params:{key} block")
    open(DOCS, "w").write(text)


def rung1(out, reps, design, waves, seed):
    os.makedirs(out, exist_ok=True)
    t = demo_terrain()
    vig = frozen.vignette()
    truth = dict(zip([s.name for s in FREE[1]], [2.5e-4, 5e-4, 0.7, 0.5]))
    report = dict(truth=truth, reps=reps, design=design, waves=waves, seed=seed, sources={})
    c = frozen.load("curves_hit.csv")
    for src in ("curves", "hifi", "instrumented"):
        ref = TableReference(frozen.load(f"{src}_reference.csv"))
        ws = history_match(1, FREE[1], default_params(), {frozen.TERRAIN_KEY: t}, [vig], ref,
                           n_reps=reps, m=design, waves=waves, seed=[seed, len(src)], log=print)
        box = ws[-1].nroy_box
        row = dict(n_nroy_last=int(ws[-1].nroy.sum()), m=design,
                   nroy_box={s.name: [float(lo), float(hi)] for s, (lo, hi) in zip(FREE[1], box)},
                   truth_inside={s.name: bool(lo <= truth[s.name] <= hi) for s, (lo, hi) in zip(FREE[1], box)})
        if src == "curves":   # the curves also constrain theta0 directly at full exposure
            from sim.vignettes import apply_theta
            keep = []
            for w in ws:
                for th, ok in zip(w.thetas, w.nroy):
                    if ok:
                        I = curves.curve_implausibility(apply_theta(default_params(), FREE[1], th), c)
                        if max(I.values()) < 3.0:
                            keep.append(th)
            keep = np.array(keep)
            row["with_hit_curves"] = dict(
                n=len(keep), range={s.name: [float(keep[:, j].min()), float(keep[:, j].max())]
                                    for j, s in enumerate(FREE[1])} if len(keep) else None)
        report["sources"][src] = row
        print(src, json.dumps(row, indent=1))
    json.dump(report, open(os.path.join(out, "rung1_recovery.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", action="store_true")
    ap.add_argument("--rung1", action="store_true")
    ap.add_argument("--out", default="runs/synthetic_rung1")
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--design", type=int, default=60)
    ap.add_argument("--waves", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.rung1:
        rung1(a.out, a.reps, a.design, a.waves, a.seed)
        return
    hashes = frozen.write(frozen.build())
    manifest = dict(code_version=code_version(), dirty_source=dirty_source(), seeds=frozen.SEEDS,
                    params_hash=frozen.params_hashes(), terrain_key=frozen.TERRAIN_KEY,
                    terrain_hash=terrain_hash(demo_terrain()), hifi_n_per_plan=frozen.HIFI_N_PER_PLAN,
                    float_format=frozen.FLOAT_FORMAT, sha256=hashes)
    json.dump(manifest, open(os.path.join(frozen.SOURCE_DIR, "manifest.json"), "w"), indent=1)
    for name, h in hashes.items():
        print(f'    "{name}": "{h}",' + ("" if frozen.FROZEN.get(name) == h else "   # CHANGED"))
    print("Paste changed hashes into FROZEN in sim/sources/frozen.py.")
    if a.docs:
        refresh_docs()


if __name__ == "__main__":
    main()
