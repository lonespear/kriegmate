"""Parameter registry for the synthetic rung-1 data sources.

Every number a generator uses is a `Param`: its value and unit, where it comes from, and why it
was chosen. `grounding` says how far to trust it:

  cited    taken from (or computed from) a named public source; the citation is in `source`
  repo     taken from this repository's own notional parameters (sim/units.py default_params, or
           the hidden truth TRUE_THETA in scripts/calibrate_ladder.py). Not externally grounded:
           the point of using them is that rung 1 should be able to recover them
  chosen   a judgement call with no source; `reasoning` says what it was chosen to do

Hit and kill values for real weapons are deliberately not researched (they would be sensitive and
are not needed to exercise the calibration method); they are all `repo`.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

GROUNDING = ("cited", "repo", "chosen")


@dataclass(frozen=True)
class Param:
    name: str
    value: object
    unit: str
    grounding: str
    source: str
    reasoning: str

    def __post_init__(self):
        if self.grounding not in GROUNDING:
            raise ValueError(f"{self.name}: grounding must be one of {GROUNDING}")


def values(params):
    """name -> value for a tuple of Params."""
    return {p.name: p.value for p in params}


def params_hash(params):
    """Short hash of the parameter values, recorded with every frozen dataset."""
    blob = json.dumps({p.name: p.value for p in params}, sort_keys=True, default=float)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def markdown_table(params):
    rows = ["| parameter | value | unit | grounding | source | reasoning |", "|---|---|---|---|---|---|"]
    for p in params:
        v = p.value if not isinstance(p.value, float) else f"{p.value:.4g}"
        rows.append(f"| `{p.name}` | {v} | {p.unit} | **{p.grounding}** | {p.source} | {p.reasoning} |")
    return "\n".join(rows)
