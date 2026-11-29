"""Regenerate the committed demo ground under data/ and print the hashes to record.

The demo ground is frozen because generating it is not bit-identical across machines (see
sim/terrain.py, DEMO_FROZEN). Run this only when the generator is meant to change, then paste
the printed hashes into DEMO_FROZEN, rerun the scripts whose results cite the demo ground
(headline.py, convergence.py), and commit the files, the hashes and the new results together.

Usage: python scripts/freeze_demo_terrain.py
"""
import os
import platform
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.terrain import DATA_DIR, DEMO_FROZEN, build_demo_terrain, terrain_hash   # noqa: E402


def main():
    for cell, (fname, old) in DEMO_FROZEN.items():
        t = build_demo_terrain(cell=cell)
        t.notes.append(f"Frozen from synthetic_terrain(seed=4, cell={cell:g}) on {platform.system()}, "
                       f"Python {platform.python_version()}, NumPy {np.__version__}.")
        path = os.path.join(DATA_DIR, fname)
        t.save(path)
        new = terrain_hash(t)
        print(f"{cell:5.1f} m  {path}  {new}" + ("  (unchanged)" if new == old else "  (CHANGED)"))
    print("Paste any changed hashes into DEMO_FROZEN in sim/terrain.py.")


if __name__ == "__main__":
    main()
