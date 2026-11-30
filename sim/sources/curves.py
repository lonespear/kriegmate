"""Source 1: synthetic "published" hit and kill curves for the rung-1 duel pair.

What it stands for: the curves a public report or textbook prints for a weapon, P(hit) against
range on a stationary, fully exposed standard target, and P(kill | hit), usually read off a figure.
They come from firing trials or a reference model, carry sampling error, and say nothing about
detection, exposure on real ground, or who wins a duel.

How it is built. The hit curve is generated from a bias-plus-random error model with independent
normal errors in each axis against a rectangular target, the standard single-shot form in the
open modelling literature (e.g. Przemieniecki, Mathematical Methods in Defense Analyses, ch. on
single-shot hit probability; Washburn & Kress, Combat Modeling, 2009). That is deliberately not
the engine's own form (circular-normal error against a circle of equal area, sim/engine.py
hit_prob), so fitting the engine to these curves carries a small structural discrepancy, as it
would against a real curve. The total angular error is set to the repo's hidden truth theta0, so
rung 1 has a known answer to recover. Each curve point is then "measured" by a binomial firing
trial and rounded to the two decimals a reader takes off a printed figure.

What rung 1 can use. Only `blue_kill_per_hit` and `red_kill_per_hit` map one to one onto rung-1
vignette metrics, because a vignette's hit rate by range band depends on how exposed the target
is on that ground, which a full-exposure curve does not know. `reference_rows` exports those two
metrics in the TableReference shape; `curve_implausibility` scores an engine parameter dict
directly against the hit curves at full exposure, which is the honest way to use them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..engine import hit_prob
from ..units import R_AT, TANK, default_params
from .registry import Param, values

PAIRS = {"tank_vs_at": (TANK, R_AT), "at_vs_tank": (R_AT, TANK)}   # (shooter type, target type)

PARAMS = (
    Param("theta0_tank", 2.5e-4, "rad", "repo",
          "scripts/calibrate_ladder.py TRUE_THETA[1]",
          "Hidden truth the rung-1 ladder test recovers; total angular error of the curve."),
    Param("theta0_at", 5e-4, "rad", "repo", "scripts/calibrate_ladder.py TRUE_THETA[1]",
          "As above, for the AT team's weapon."),
    Param("pk_tank_at", 0.7, "prob", "repo", "scripts/calibrate_ladder.py TRUE_THETA[1]",
          "P(kill | hit), tank on AT team."),
    Param("pk_at_tank", 0.5, "prob", "repo", "scripts/calibrate_ladder.py TRUE_THETA[1]",
          "P(kill | hit), AT team on tank."),
    Param("area_tank", 6.0, "m^2", "repo", "sim/units.py default_params area[TANK]",
          "Presented area of the tank target; the curve uses a square of this area."),
    Param("area_at", 1.0, "m^2", "repo", "sim/units.py default_params area[R_AT]",
          "Presented area of the AT team; square of this area."),
    Param("bias_share", 0.3, "fraction of error variance", "chosen", "none",
          "Share of total aim-error variance that is a fixed bias (same for every shot of a "
          "trial) rather than round-to-round. Real error budgets have both; 0.3 is a middle value "
          "that makes the curve visibly non-circular-normal without dominating it. Not researched."),
    Param("ranges_m", [250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500], "m", "chosen",
          "none", "Range points a printed curve typically shows, out to the 2500 m engagement limit "
          "in default_params RMAX."),
    Param("shots_per_point", 40, "rounds", "chosen", "none",
          "Firing-trial size behind each curve point. Gives a binomial standard error of 0.05-0.08 "
          "mid-curve, the order of uncertainty a curve read off a figure plausibly carries. Not "
          "researched; trial sizes are rarely published."),
    Param("hits_for_pk", 60, "hits", "chosen", "none",
          "Number of hits behind each P(kill | hit) estimate (SE about 0.06)."),
    Param("read_off_decimals", 2, "decimals", "chosen", "none",
          "Values read off a printed figure are reported to two decimals."),
)


def true_hit_curve(R, theta0, area, bias_share, bias=None):
    """P(hit) on a square target of the given area with bias-plus-random normal errors.

    Angular error variance theta0^2 is split into a bias part (bias_share) and a random part. With
    `bias` None the bias is integrated out (the curve averaged over trials, each trial drawing its
    own bias in both axes); otherwise `bias` = (bx, by) in rad is held fixed."""
    R = np.asarray(R, float)
    half = np.sqrt(area) / 2
    sr = R * theta0 * np.sqrt(1 - bias_share)
    if bias is not None:
        bx, by = bias
        px = norm.cdf((half - R * bx) / sr) - norm.cdf((-half - R * bx) / sr)
        py = norm.cdf((half - R * by) / sr) - norm.cdf((-half - R * by) / sr)
        return px * py
    # integrating a normal bias of SD sb over the box gives a normal of SD sqrt(sr^2 + sb^2) per
    # axis for the marginal per-shot probability
    s = R * theta0
    p1 = norm.cdf(half / s) - norm.cdf(-half / s)
    return p1 * p1


def generate(seed=20261129, params=PARAMS):
    """Return (curves, pk) DataFrames: the "published" curves with standard errors."""
    v = values(params)
    rng = np.random.default_rng(seed)
    rows = []
    for pair, (s, t) in PAIRS.items():
        theta0 = v["theta0_tank"] if s == TANK else v["theta0_at"]
        area = v["area_at"] if t == R_AT else v["area_tank"]
        for R in v["ranges_m"]:
            n = v["shots_per_point"]
            # one trial per range point: draw its fixed bias, then n rounds
            sb = theta0 * np.sqrt(v["bias_share"])
            bias = rng.normal(0, sb, 2)
            p_trial = float(true_hit_curve(R, theta0, area, v["bias_share"], bias))
            k = int(rng.binomial(n, p_trial))
            p_hat = round(k / n, v["read_off_decimals"])
            # The reported SE is the binomial one, as a figure's error bar usually is. Each point's
            # trial drew its own bias, so points scatter about the marginal curve by more than
            # that SE: the reported uncertainty understates the real one, as it often does.
            se = np.sqrt(max(p_hat * (1 - p_hat), 0.25 / n) / n)
            rows.append(dict(pair=pair, range_m=R, target_area_m2=area, n_rounds=n, hits=k,
                             p_hit=p_hat, se=round(float(se), 4),
                             p_hit_true_marginal=round(float(true_hit_curve(R, theta0, area, v["bias_share"])), 4)))
    curves = pd.DataFrame(rows)
    pk_rows = []
    for pair, name in (("tank_vs_at", "pk_tank_at"), ("at_vs_tank", "pk_at_tank")):
        n = v["hits_for_pk"]
        k = int(rng.binomial(n, v[name]))
        p_hat = round(k / n, v["read_off_decimals"])
        pk_rows.append(dict(pair=pair, n_hits=n, kills=k, p_kill_given_hit=p_hat,
                            se=round(float(np.sqrt(max(p_hat * (1 - p_hat), 0.25 / n) / n)), 4)))
    return curves, pd.DataFrame(pk_rows)


def reference_rows(pk, terrain_keys, vignette):
    """TableReference rows for the two metrics the curves inform directly (kill per hit).

    One identical row per terrain key: P(kill | hit) does not depend on the ground. Repeating it
    adds outputs to the cutoff rule's count but no new information, so prefer one terrain key."""
    by = pk.set_index("pair")
    rows = []
    for tk in terrain_keys:
        rows.append(dict(terrain_key=tk, rung=vignette.rung, armor=vignette.armor, recon=vignette.recon,
                         fires=vignette.fires, red_coa=vignette.red_coa, source="curves",
                         blue_kill_per_hit=by.loc["tank_vs_at", "p_kill_given_hit"],
                         blue_kill_per_hit_var=by.loc["tank_vs_at", "se"] ** 2,
                         red_kill_per_hit=by.loc["at_vs_tank", "p_kill_given_hit"],
                         red_kill_per_hit_var=by.loc["at_vs_tank", "se"] ** 2))
    return pd.DataFrame(rows)


def curve_implausibility(P, curves, disc_frac=0.05, disc_abs=0.02):
    """Implausibility of an engine parameter dict against the hit curves, at full exposure.

    For each curve point, the engine's stationary hit probability (sim/engine.py hit_prob, vis = 1)
    is compared with the published value: I = |f - z| / sqrt(se^2 + disc^2), with the same
    discrepancy convention as sim/calibrate.py. Returns {(pair, range_m): I}."""
    P = P or default_params()
    out = {}
    for row in curves.itertuples():
        s, t = PAIRS[row.pair]
        f = float(hit_prob(row.range_m, 1.0, P["area"][t], P["theta0"][s], 0, 0, 0, 0, 0, 0))
        disc = disc_frac * abs(row.p_hit) + disc_abs
        out[row.pair, row.range_m] = abs(f - row.p_hit) / np.sqrt(row.se ** 2 + disc ** 2)
    return out
