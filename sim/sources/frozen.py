"""Build, freeze and load the three synthetic rung-1 datasets.

The frozen copies live in data/synthetic_rung1/ and are checked by SHA-256 on load, like the demo
ground (sim/terrain.py DEMO_FROZEN). They are built on the frozen demo ground at 25 m, keyed
terrain_key "demo25", with the rung-1 vignette sized for it (rung_vignettes(1, half=2000)).

To regenerate (only when a generator or a parameter is meant to change):
    python scripts/make_synthetic_sources.py
It rewrites the files and the manifest and prints the hashes to paste into FROZEN below; the
test tests/test_sources.py::test_frozen_sources_hash fails until they match.
"""
from __future__ import annotations

import hashlib
import io
import os

import pandas as pd

from ..terrain import DATA_DIR, demo_terrain
from ..vignettes import rung_vignettes
from . import curves, hifi, instrumented
from .registry import params_hash

SOURCE_DIR = os.path.join(DATA_DIR, "synthetic_rung1")
TERRAIN_KEY = "demo25"
SEEDS = dict(curves=20261129, hifi=20261129, instrumented=20261130)
HIFI_N_PER_PLAN = 800
FLOAT_FORMAT = "%.6g"     # rounds away last-digit differences between machines

FROZEN = {   # file under data/synthetic_rung1/ -> sha256 of its bytes
    "curves_hit.csv": "c8add5233bc6511347eef25e6b6da72ee491d602f4bc61d7775d7e05e41eaa35",
    "curves_pk.csv": "8ce578ee35b9eae91113340ebce3e3a07d0969c075f23804a706a4745fa49511",
    "curves_reference.csv": "dd9f5d6ca04e19650aff60fb327521ef5a1f2f2961284f49f48e1ef8bc699b61",
    "hifi_runs.csv": "d90479ed60bb860bf663dc926c4b4eca6cda200a44443d211bd838662c9a61fc",
    "hifi_shots.csv": "8ab363e1724f163416ab76d219c6200d63830bcd7012f8f2340862bed9f78127",
    "hifi_reference.csv": "8a0991af8d75bee4fa866cf36e7e038506e094b6dcfea08c923856275918ab46",
    "instrumented_events.csv": "8f82b47d153f84e5a9ff396d78954433d54ca3b54de6a57f0e87d2631594222d",
    "instrumented_exercises.csv": "1f9278285324df50b47b2d6bd3c0e60b840a9973d1f64377ca23bca64a2fe4f9",
    "instrumented_reference.csv": "79a188491698fae0b71f529c18839f290cbcc5e7ecfd04051b34b6dfff69cb89",
}


def vignette():
    return rung_vignettes(1, half=2000.0)[0]


def build():
    """Generate every dataset from scratch. Returns {file name: DataFrame}."""
    vig, terrains = vignette(), {TERRAIN_KEY: demo_terrain()}
    c, pk = curves.generate(seed=SEEDS["curves"])
    runs, shots = hifi.generate(terrains, vig, n_per_plan=HIFI_N_PER_PLAN, seed=SEEDS["hifi"])
    ev, ex, _latent = instrumented.generate(terrains, vig, seed=SEEDS["instrumented"])
    return {"curves_hit.csv": c, "curves_pk.csv": pk,
            "curves_reference.csv": curves.reference_rows(pk, [TERRAIN_KEY], vig),
            "hifi_runs.csv": runs, "hifi_shots.csv": shots,
            "hifi_reference.csv": hifi.summarize(runs, vig),
            "instrumented_events.csv": ev, "instrumented_exercises.csv": ex,
            "instrumented_reference.csv": instrumented.summarize(ev, ex, vig)}


def to_bytes(df):
    buf = io.StringIO()
    df.to_csv(buf, index=False, float_format=FLOAT_FORMAT, lineterminator="\n")
    return buf.getvalue().encode()


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def write(frames, out_dir=SOURCE_DIR):
    os.makedirs(out_dir, exist_ok=True)
    hashes = {}
    for name, df in frames.items():
        b = to_bytes(df)
        with open(os.path.join(out_dir, name), "wb") as f:
            f.write(b)
        hashes[name] = sha256(b)
    return hashes


def params_hashes():
    return {"curves": params_hash(curves.PARAMS), "hifi": params_hash(hifi.PARAMS),
            "instrumented": params_hash(instrumented.PARAMS)}


def load(name, verify=True):
    """Load one frozen dataset and check its hash."""
    path = os.path.join(SOURCE_DIR, name)
    with open(path, "rb") as f:
        b = f.read()
    if verify and sha256(b) != FROZEN[name]:
        raise ValueError(f"{path} has hash {sha256(b)[:12]}, expected {FROZEN[name][:12]}. The file was "
                         "changed or regenerated; see sim/sources/frozen.py.")
    return pd.read_csv(io.BytesIO(b))


def reference(source, verify=True):
    """A TableReference for one source: 'curves', 'hifi' or 'instrumented'."""
    from ..calibrate import TableReference
    return TableReference(load(f"{source}_reference.csv", verify))
