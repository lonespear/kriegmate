"""Source 3: synthetic instrumented-training engagement logs (NTC/JRTC style).

What it stands for: the record a combat training centre's instrumentation keeps of force-on-force
duels fought with laser engagement simulators (MILES): a fire-event log pairing shooters and
targets with positions, and each player's casualty status at the end. Real such data are
restricted and noisy; this module reproduces the noise, with every rate taken from the public
record where one exists (ARI, GAO, NPS and RAND reports, listed in PARAMS).

How it is built, in two layers.

1. The exercise itself. The duels are the source-2 duel model on the same ground, with one
   training artifact: a hit only counts if the target's laser detectors register it, which
   happens less often than a real round would hit, and less often still when the target is
   partly hidden (foliage, dust and smoke block the laser; GAO 1986, OTA 1993, MILES 2000 ORD).
   An unregistered hit leaves the target fighting. So the training truth already differs from
   combat: this is a real property of the data, not noise to average away.
2. The record of it. Exercises are unevenly sampled across Red plans (negative binomial counts);
   some records are lost whole (tracking loss in low ground); fire events drop out (late or
   garbled messages); only some fire events are paired to a target with a range; recorded ranges
   carry position error, with occasional large spikes; times are quantized to the position update
   interval. Casualty status at the end is taken as complete, as observer-controllers reconcile it.

`summarize` then computes the rung-1 metrics the way an analyst would from the record alone:
hit rates by band from paired shots only, kill per hit from recorded hits. Those estimates are
biased relative to the latent exercise (fewer recorded hits push kill per hit up; range error moves
shots across band edges) and, through registration, relative to combat. Calibrating kriegmate to
them without modelling the record is the mistake this dataset is built to expose.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..vignettes import BANDS
from . import hifi
from .registry import Param, values

PARAMS = (
    Param("p_register", 0.865, "prob", "cited",
          "Markowitz et al., I/ITSEC 2020 paper 20297: 85-88% of shots produced a detector response "
          "out to 100 m over 4,700+ trials",
          "Moderately grounded: the only measured registration rate found, and for an area "
          "weapon, not a direct-fire laser; taken as the registration rate at full exposure."),
    Param("register_power", 0.5, "exponent", "chosen",
          "qualitative: GAO/NSIAD-86-130 (1986); OTA-ISC-537 (1993); MILES 2000 ORD (1996)",
          "Registration falls as the target is hidden (laser blocked by foliage, dust, smoke). No "
          "rate is published; registration ~ exposure^0.5 halves at a quarter exposure."),
    Param("mean_exercises_per_plan", 80, "duels", "chosen", "none",
          "Mean recorded duels per Red plan; about 240 in all, a few rotations' worth."),
    Param("nb_dispersion", 2.0, "negative-binomial k", "chosen", "none",
          "Unequal sampling: counts per plan vary with coefficient of variation about 0.7, since "
          "which situations a rotation records is not designed. Not researched."),
    Param("p_record_lost", 0.10, "prob per duel", "chosen",
          "qualitative: GAO/NSIAD-86-130 (vehicles in valleys and trenches lost; some firings, "
          "hits and kills not collected); Kemper, ARI CR 96-83 (1996), system breakdowns",
          "No rate is published; 10% is a judgement for a modern system."),
    Param("p_event_late", 0.064, "prob per fire event", "cited",
          "Briscoe, ARI Research Note 87-12 (1987): events delayed past 25 s are discarded; "
          "87.4%, 93.6% and 98.7% kept in three battles (middle value used)",
          "1980s system; strong as a measurement, weak as a modern rate."),
    Param("p_event_garbled", 0.0085, "prob per fire event", "cited",
          "Briscoe 1987: 3,889 of 456,009 messages garbled or invalid", "As above."),
    Param("p_paired_tank", 0.45, "prob per fire event", "cited",
          "East, NPS thesis (1991): range recorded for about 45% of tank main-gun shots "
          "(test range, not NTC)", "Share of the tank's fire events paired to a target with a range."),
    Param("p_paired_at", 0.25, "prob per fire event", "cited",
          "Viana, NPS thesis (1992): about 75% of engagement-range records unusable (test range)",
          "Weakly grounded for this weapon: East found far lower pairing for some weapons (4%); "
          "25% is the general rate."),
    Param("sigma_pos", 10.0, "m per axis per player", "cited",
          "Young, NPS thesis (1991): 1980s range system about 5 m with extra effort, GPS projected "
          "about 10 m for moving vehicles; Cady, RAND RGSD-406 (2018): 'on the order of meters'",
          "Range error is the difference of two players' errors, SD sqrt(2) x 10 = 14 m."),
    Param("p_spike", 0.02, "prob per paired event", "chosen",
          "Viana 1992 (position tracks show jitter, large spikes and gaps)",
          "Spike structure is documented; its rate is not, so 2% is a judgement."),
    Param("spike_sd", 250.0, "m", "chosen", "Viana 1992 (structure only)",
          "Spike size: enough to move a shot across a 500 m band edge."),
    Param("time_quantum", 6.0, "s", "cited",
          "Cady 2018: positions updated up to every 6 s; Briscoe 1987: 5 s polling",
          "Recorded event and end times are rounded to this interval."),
)


def generate(terrains, vignette, seed=20261130, params=PARAMS, hifi_params=hifi.PARAMS, n_plans=3):
    """Return (events, exercises, latent): the recorded fire-event log, the recorded exercise
    table, and the latent (true) per-duel runs of the training exercise, for checking."""
    v = values(params)
    rng = np.random.default_rng([seed, 0])
    k = v["nb_dispersion"]
    counts = {(tk, p): int(rng.negative_binomial(k, k / (k + v["mean_exercises_per_plan"])))
              for tk in terrains for p in range(n_plans)}
    latent, shots = hifi.generate(terrains, vignette, seed=seed, params=hifi_params, n_plans=n_plans,
                                  n_per_plan_by=counts, p_register=v["p_register"],
                                  register_power=v["register_power"])
    latent.insert(0, "exercise_id", np.arange(len(latent)))
    key = ["terrain_key", "plan", "rep"]
    shots = shots.merge(latent[key + ["exercise_id"]], on=key)

    rng = np.random.default_rng([seed, 1])
    kept = latent.exercise_id[rng.random(len(latent)) >= v["p_record_lost"]]
    ev = shots[shots.exercise_id.isin(kept)].copy()
    ev = ev[(rng.random(len(ev)) >= v["p_event_late"]) & (rng.random(len(ev)) >= v["p_event_garbled"])]
    p_pair = np.where(ev.side == "blue", v["p_paired_tank"], v["p_paired_at"])
    paired = rng.random(len(ev)) < p_pair
    err = rng.normal(0, np.sqrt(2) * v["sigma_pos"], len(ev))
    err += np.where(rng.random(len(ev)) < v["p_spike"], rng.normal(0, v["spike_sd"], len(ev)), 0.0)
    q = v["time_quantum"]
    events = pd.DataFrame(dict(
        exercise_id=ev.exercise_id.to_numpy(), terrain_key=ev.terrain_key.to_numpy(), plan=ev.plan.to_numpy(),
        t_s=np.round(ev.t_s.to_numpy() / q) * q, shooter_side=ev.side.to_numpy(),
        range_m=np.where(paired, np.round(np.maximum(ev.range_m.to_numpy() + err, 0.0)), np.nan),
        hit=ev.hit.to_numpy().astype(int), kill=ev.kill.to_numpy().astype(int)))
    ex = latent[latent.exercise_id.isin(kept)]
    exercises = pd.DataFrame(dict(
        exercise_id=ex.exercise_id, terrain_key=ex.terrain_key, plan=ex.plan,
        end_min=np.round(ex.minutes * 60 / q) * q / 60, blue_lost=ex.blue_lost, red_lost=ex.red_lost,
        win=ex.win, timeout=ex.timeout)).reset_index(drop=True)
    return events.reset_index(drop=True), exercises, latent


def per_exercise(events, exercises):
    """Per-exercise shot and hit counts as an analyst would tabulate them from the record: by
    band from paired events (recorded range), totals from every recorded hit."""
    out = exercises.rename(columns={"end_min": "minutes"}).copy()
    e = events.copy()
    e["band"] = np.where(e.range_m.notna(), np.digitize(e.range_m.fillna(0), hifi.BAND_EDGES), -1)
    for side in ("blue", "red"):
        es = e[e.shooter_side == side]
        for qi, b in enumerate(BANDS):
            sub = es[es.band == qi]
            out[f"{side}_shots_{b}"] = out.exercise_id.map(sub.groupby("exercise_id").size()).fillna(0)
            out[f"{side}_hits_{b}"] = out.exercise_id.map(sub.groupby("exercise_id").hit.sum()).fillna(0)
        out[f"{side}_hits_total"] = out.exercise_id.map(es.groupby("exercise_id").hit.sum()).fillna(0)
    return out


def summarize(events, exercises, vignette):
    """TableReference rows from the record alone (the naive analyst's estimate)."""
    return hifi.summarize(per_exercise(events, exercises), vignette, source="instrumented")
