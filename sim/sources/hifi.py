"""Source 2: synthetic "higher-fidelity model" runs of the rung-1 duel vignette.

What it stands for: a reference simulation of the kind OneSAF or JCATS provides, run on the same
duel vignettes as kriegmate's rung 1, which models what kriegmate's tick engine simplifies away.
It reports per-replication outcomes, a per-shot log, and detection times and ranges, and its
summary has the TableReference shape rung 1 consumes.

It is a separate model, not kriegmate's engine at other parameters, so calibrating kriegmate
against it carries real structural discrepancy. On the same ground and Red positions (the same
Scenario tables), it differs in five ways:

1. Detection follows the open electro-optical acquisition literature rather than kriegmate's
   range-squared hazard: the ACQUIRE target transfer probability function gives the asymptotic
   probability P_inf from the cycles a sensor resolves across the target's critical dimension
   (Johnson criteria), and the Night Vision Lab search model gives the time to detect with time
   constant tau = 3.4 / P_inf seconds per field of view, slowed by the number of fields of view in
   the search sector. A shooter that fires is cued: the other side detects it with a fixed
   probability per shot.
2. Time runs in 1 s steps, not 7.5 s ticks, and each side fires after a lay time and a reload
   drawn from a gamma distribution (more regular than kriegmate's per-tick coin flip).
3. Aim error has a fixed bias per engagement plus round-to-round random error, against a
   rectangular target whose visible height is the exposed fraction, so successive shots in one
   duel are correlated.
4. The AT team's missile has a time of flight, needs its gunner alive until impact, and the team
   cannot fire again until it lands.
5. No suppression and no target-choice model (a duel has one target).

The hit and kill truths are the repo's hidden rung-1 truth (TRUE_THETA), so the history match
has a known answer; detection, timing and cueing are the new, independently chosen mechanics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..scenario import Scenario
from ..units import DUEL
from ..vignettes import BANDS, _ratio
from .registry import Param, values

BAND_EDGES = np.array([500.0, 1000.0])

PARAMS = (
    # ---- hit and kill truth (repo)
    Param("theta0_tank", 2.5e-4, "rad", "repo", "scripts/calibrate_ladder.py TRUE_THETA[1]",
          "Total stationary aim error (bias plus random) of the tank."),
    Param("theta0_at", 5e-4, "rad", "repo", "scripts/calibrate_ladder.py TRUE_THETA[1]",
          "Total stationary aim error of the AT team."),
    Param("pk_tank_at", 0.7, "prob", "repo", "scripts/calibrate_ladder.py TRUE_THETA[1]", "P(kill | hit)."),
    Param("pk_at_tank", 0.5, "prob", "repo", "scripts/calibrate_ladder.py TRUE_THETA[1]", "P(kill | hit)."),
    Param("theta_s_tank", 5e-4, "rad", "repo", "sim/units.py default_params theta_s[TANK]",
          "Extra random error when the tank fires on the move."),
    Param("theta_t_at", 3e-4, "rad", "repo", "sim/units.py default_params theta_t[R_AT]",
          "Extra random error when the AT team engages a moving tank."),
    Param("area_tank", 6.0, "m^2", "repo", "sim/units.py default_params area", "Target is a square of this area."),
    Param("area_at", 1.0, "m^2", "repo", "sim/units.py default_params area", "Target is a square of this area."),
    Param("bias_share", 0.3, "fraction of error variance", "chosen", "none",
          "Share of aim-error variance that is a fixed bias per engagement. Same value as source 1, "
          "so the two sources agree on the weapon. Not researched."),
    Param("rmax", 2500.0, "m", "repo", "sim/units.py default_params RMAX", "Maximum engagement range, both sides."),
    Param("ammo_at", 3, "missiles", "repo", "sim/units.py default_params ammo[R_AT]", "AT team's load."),
    Param("red_posture", 0.6, "exposure multiplier", "repo", "sim/units.py default_params red_posture",
          "Prepared position reduces the AT team's exposed height."),
    Param("speed_tank", 5.0, "m/s", "repo", "sim/units.py default_params speed[TANK] (75 m per 15 s)",
          "Open-ground speed, times the route's terrain speed factor."),
    # ---- timing
    Param("shot_interval_tank", 16.4, "s", "repo",
          "derived from default_params fire_rate[TANK] = 0.6 per 15 s: 15 / -ln(1 - 0.6)",
          "Mean time from detection to first shot and between shots, matched to the engine's mean "
          "rate so timing differs in shape, not in mean."),
    Param("shot_interval_at", 42.1, "s", "repo",
          "derived from default_params fire_rate[R_AT] = 0.3 per 15 s: 15 / -ln(1 - 0.3)",
          "Mean engagement cycle of the AT team, as above."),
    Param("interval_shape", 4.0, "gamma shape", "chosen", "none",
          "Gamma shape 4 (coefficient of variation 0.5): crew drills make intervals more regular "
          "than the exponential the engine implies (shape 1). Not researched."),
    Param("missile_speed", 200.0, "m/s", "chosen", "none",
          "Notional mean flight speed so a 1 km shot takes 5 s. Deliberately not researched; only "
          "its order of magnitude (seconds of flight) matters for the mechanic."),
    # ---- detection: ACQUIRE + NVL search (open electro-optics literature)
    Param("n50_tank_target", 0.75, "cycles", "cited",
          "NVESD thermal-imager practice, detection N50 = 0.75 (revised from Johnson 1958's 1.0): "
          "Leonardo DRS white paper 'The Truth About Range Data' (MR-2014-10-683); Lombardo, "
          "Photonics 1998; low-clutter value in O'Kane et al., RTO-MP-SCI-145, 2004",
          "Cycles across the critical dimension for a 50% chance of detecting a tank in the open."),
    Param("n50_at_target", 1.5, "cycles", "cited",
          "O'Kane, Page, Wilson & Bohan, 'Cycle Criteria for Detection of Camouflaged Targets', "
          "RTO-MP-SCI-145, 2004 (moderate clutter: 1.5)",
          "A dug-in, camouflaged AT team is a camouflaged target in moderate clutter."),
    Param("acquire_e0", 2.7, "-", "cited",
          "ACQUIRE target transfer probability function, E = 2.7 + 0.7 N/N50 (O'Kane et al. 2004; "
          "also restated in US Patent 7,149,652)", "TTPF exponent intercept."),
    Param("acquire_e1", 0.7, "-", "cited", "As above", "TTPF exponent slope."),
    Param("search_k", 3.4, "s", "cited",
          "NVL search model, P(t) = P_inf (1 - exp(-t / tau)), tau = 3.4 / P_inf s per field of "
          "view (Nicoll & Hsu, IDA Paper P-3036, 1995; origin Howe, IR&EO Systems Handbook vol. 4, 1993)",
          "In a changing scene the model is applied as a hazard P_inf / tau = P_inf^2 / 3.4 per "
          "second, the static model's initial rate. Nicoll & Hsu note 3.4 / P_inf fits poorly when "
          "P_inf is low; at duel ranges P_inf is near 1 here."),
    Param("fc_tank", 8.0, "cycles/mrad", "chosen",
          "Nyquist limit 1 / (2 IFOV) with IFOV = pixel pitch / focal length (method: DRS white paper "
          "above); value is a generic narrow-field thermal sight, IFOV about 0.06 mrad",
          "Weakly grounded: no public source gives a vehicle sight's resolution, so the number is "
          "derived from a generic 640-pixel imager across a 2 degree field."),
    Param("fc_at", 4.0, "cycles/mrad", "chosen", "Same method, man-portable sight, IFOV about 0.12 mrad",
          "Weakly grounded, as above: a smaller, lighter sight resolves about half as finely."),
    Param("dc_tank", 2.3, "m", "cited",
          "Generic vehicle critical dimension 2.3 m (sqrt of viewed area rule, D'Agostino; DRS white "
          "paper; Lombardo 1998)", "Critical dimension of the tank target."),
    Param("dc_at", 0.75, "m", "chosen",
          "Standing person 1.8 m x 0.5 m gives 0.95 m (DRS white paper); a team in a fighting "
          "position shows less", "Weakly grounded: 0.75 m is a judgement for two people partly "
          "below ground; the exposure fraction from the terrain then shrinks it further (critical "
          "dimension times the square root of the visible fraction)."),
    Param("n_fov_tank", 6.0, "fields of view", "chosen",
          "tau_FOR about n x tau_FOV (field-of-regard search, Edwards, Vollmerhausen, Driggers & "
          "Grove, Proc. SPIE 5076, 2003; exact constants not obtained)",
          "A 60 degree search sector scanned with a 10 degree wide field: about 6 fields. Weakly grounded."),
    Param("n_fov_at", 3.0, "fields of view", "chosen", "As above",
          "The AT team watches a narrower, pre-planned engagement area, about 3 fields. Weakly grounded."),
    Param("p_cue", 0.5, "prob per shot", "chosen", "none",
          "Chance that a shot (muzzle flash or launch signature) gives away an undetected shooter. "
          "Not researched; set so a first shot that misses usually, not always, reveals the shooter."),
    Param("dt", 1.0, "s", "chosen", "none", "Time step; short against every interval above."),
    Param("max_minutes", 30.0, "min", "repo", "sim/vignettes.py rung_config(1)", "Time limit of the rung-1 vignette."),
)


def acquire_pinf(N, n50, e0, e1):
    """ACQUIRE target transfer probability function."""
    x = np.maximum(N, 0) / n50
    E = e0 + e1 * x
    with np.errstate(divide="ignore"):
        z = E * np.log(x)                       # P = x^E / (1 + x^E) = logistic(E log x)
    return 0.5 * (1 + np.tanh(z / 2))


def _gamma(rng, mean, shape, size):
    return rng.gamma(shape, mean / shape, size)


def _band(d):
    return np.digitize(d, BAND_EDGES)


def simulate_plan(tab, n, rng, v, p_register=None, register_power=0.0):
    """Run n duels on one Scenario table set (rung-1 roster, Maneuver). Returns (runs, shots).

    p_register: None for the model itself. A probability turns it into a laser-engagement
    training exercise (source 3): a hit counts only if the target's detectors register it, with
    probability p_register * exposure ** register_power, and an unregistered hit leaves the target
    fighting, as it does in training."""
    def register(expo):
        if p_register is None:
            return np.ones(n)
        return p_register * np.clip(expo, 0, 1) ** register_power

    cum, L = tab["cum"][0], tab["length"][0]
    dist, visR, visB = tab["dist"][0, :, 0], tab["visR"][0, :, 0], tab["visB"][0, :, 0]
    conceal, spd = tab["conceal"][0], tab["speed_fac"][0]
    r_expo = v["red_posture"] * float(tab["r_conceal"][0])
    T = int(round(v["max_minutes"] * 60 / v["dt"]))
    dt = v["dt"]

    s = np.zeros(n)
    b_alive, r_alive = np.ones(n, bool), np.ones(n, bool)
    done = np.zeros(n, bool)
    t_end = np.full(n, T * dt)
    det_b, det_r = np.zeros(n, bool), np.zeros(n, bool)          # tank sees AT; AT sees tank
    t_det_b, t_det_r = np.full(n, np.nan), np.full(n, np.nan)
    r_det_b, r_det_r = np.full(n, np.nan), np.full(n, np.nan)
    next_b, next_r = np.full(n, np.inf), np.full(n, np.inf)
    ammo = np.full(n, v["ammo_at"])
    flight_t = np.full(n, np.inf)                                # impact time of a missile in flight
    flight_hit = np.zeros(n, bool)
    flight_kill = np.zeros(n, bool)
    flight_d = np.zeros(n)
    bias_b = rng.normal(0, v["theta0_tank"] * np.sqrt(v["bias_share"]), (n, 2))
    bias_r = rng.normal(0, v["theta0_at"] * np.sqrt(v["bias_share"]), (n, 2))
    sr_b0 = v["theta0_tank"] * np.sqrt(1 - v["bias_share"])
    sr_r0 = v["theta0_at"] * np.sqrt(1 - v["bias_share"])
    shots = {k: [] for k in ("rep", "t_s", "side", "range_m", "target_exposure", "hit", "kill")}
    sb_cnt, hb_cnt, sr_cnt, hr_cnt = (np.zeros((n, 3)) for _ in range(4))
    ar = np.arange(n)

    def log(mask, t, side, d, expo, hit, kill):
        idx = np.flatnonzero(mask)
        shots["rep"].append(idx)
        shots["t_s"].append(np.full(len(idx), t))
        shots["side"].append(np.full(len(idx), side))
        shots["range_m"].append(d[idx] if np.ndim(d) else np.full(len(idx), d))
        shots["target_exposure"].append(expo[idx] if np.ndim(expo) else np.full(len(idx), expo))
        shots["hit"].append(hit[idx])
        shots["kill"].append(kill[idx])

    def box_hit(R, bias, sr, area, expo, u):
        half_w = np.sqrt(area) / 2
        half_h = half_w * np.maximum(expo, 0)
        x = R * (bias[:, 0] + sr * u[:, 0])
        y = R * (bias[:, 1] + sr * u[:, 1])
        return (np.abs(x) <= half_w) & (np.abs(y) <= half_h)

    for step in range(T):
        t = step * dt
        live = ~done
        if not live.any():
            break
        k = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(cum) - 1)
        D = dist[k]
        moving = live & (s < L - 1e-6)
        vis_r = visR[k] * r_expo                          # AT team as seen from the tank
        vis_b = visB[k] * conceal[k]                      # tank as seen from the AT team

        # ---- detection: ACQUIRE P_inf, NVL search hazard P_inf / tau = P_inf^2 / k / n_fov
        Rk = np.maximum(D, 50.0) / 1000.0
        N_b = v["fc_tank"] * v["dc_at"] * np.sqrt(vis_r) / Rk
        N_r = v["fc_at"] * v["dc_tank"] * np.sqrt(vis_b) / Rk
        p_b = acquire_pinf(N_b, v["n50_at_target"], v["acquire_e0"], v["acquire_e1"])
        p_r = acquire_pinf(N_r, v["n50_tank_target"], v["acquire_e0"], v["acquire_e1"])
        h_b = p_b ** 2 / v["search_k"] / v["n_fov_tank"]
        h_r = p_r ** 2 / v["search_k"] / v["n_fov_at"]
        new_b = live & ~det_b & (vis_r > 0) & (rng.random(n) < 1 - np.exp(-h_b * dt))
        new_r = live & ~det_r & (vis_b > 0) & (rng.random(n) < 1 - np.exp(-h_r * dt))
        for new, det, td, rd in ((new_b, det_b, t_det_b, r_det_b), (new_r, det_r, t_det_r, r_det_r)):
            det |= new
            td[new], rd[new] = t, D[new]
        # a side that has just detected starts laying on the target
        next_b = np.where(new_b, t + _gamma(rng, v["shot_interval_tank"], v["interval_shape"], n), next_b)
        next_r = np.where(new_r, t + _gamma(rng, v["shot_interval_at"], v["interval_shape"], n), next_r)

        # ---- tank fires
        fire_b = live & det_b & (next_b <= t) & (D <= v["rmax"]) & (vis_r > 0)
        sr_b = np.sqrt(sr_b0 ** 2 + v["theta_s_tank"] ** 2 * moving)
        hit_b = fire_b & box_hit(D, bias_b, sr_b, v["area_at"], vis_r, rng.standard_normal((n, 2)))
        hit_b &= rng.random(n) < register(vis_r)
        kill_b = hit_b & (rng.random(n) < v["pk_tank_at"])
        log(fire_b, t, "blue", D, vis_r, hit_b, kill_b)
        q = _band(D)
        sb_cnt[ar[fire_b], q[fire_b]] += 1
        hb_cnt[ar[hit_b], q[hit_b]] += 1
        next_b = np.where(fire_b, t + _gamma(rng, v["shot_interval_tank"], v["interval_shape"], n), next_b)

        # ---- AT team launches (one missile in flight at a time)
        fire_r = (live & det_r & (next_r <= t) & (D <= v["rmax"]) & (vis_b > 0) & (ammo > 0)
                  & ~np.isfinite(flight_t))
        sr_r = np.sqrt(sr_r0 ** 2 + v["theta_t_at"] ** 2 * moving)
        flight_hit = np.where(fire_r, box_hit(D, bias_r, sr_r, v["area_tank"], vis_b,
                                              rng.standard_normal((n, 2)))
                              & (rng.random(n) < register(vis_b)), flight_hit)
        flight_kill = np.where(fire_r, flight_hit & (rng.random(n) < v["pk_at_tank"]), flight_kill)
        flight_d = np.where(fire_r, D, flight_d)
        flight_t = np.where(fire_r, t + D / v["missile_speed"], flight_t)
        ammo = ammo - fire_r
        q = _band(D)
        sr_cnt[ar[fire_r], q[fire_r]] += 1
        rexpo_log = vis_b.copy()

        # ---- cueing: a shot can give away an undetected shooter
        cue_r = fire_b & ~det_r & (rng.random(n) < v["p_cue"])
        cue_b = fire_r & ~det_b & (rng.random(n) < v["p_cue"])
        for cue, det, td, rd in ((cue_b, det_b, t_det_b, r_det_b), (cue_r, det_r, t_det_r, r_det_r)):
            det |= cue
            td[cue], rd[cue] = t, D[cue]
        next_b = np.where(cue_b, t + _gamma(rng, v["shot_interval_tank"], v["interval_shape"], n), next_b)
        next_r = np.where(cue_r, t + _gamma(rng, v["shot_interval_at"], v["interval_shape"], n), next_r)

        # ---- missile impact (the gunner must still be alive; the tank's kill this step counts first
        # only if it lands in the same step, i.e. both resolve simultaneously)
        arrive = live & (flight_t <= t + dt) & np.isfinite(flight_t)
        guided = arrive & r_alive
        hit_r = guided & flight_hit
        killr = guided & flight_kill
        if arrive.any():
            log(arrive, t, "red", flight_d, rexpo_log, hit_r, killr)
            qa = _band(flight_d)
            hr_cnt[ar[hit_r], qa[hit_r]] += 1
        next_r = np.where(arrive, np.maximum(next_r, t + _gamma(rng, v["shot_interval_at"], v["interval_shape"], n)),
                          next_r)
        flight_t = np.where(arrive, np.inf, flight_t)

        # ---- state update
        r_alive &= ~kill_b
        b_alive &= ~killr
        ended = live & (~r_alive | ~b_alive)
        t_end = np.where(ended, t + dt, t_end)
        done |= ended
        s = np.where(moving & ~done, np.minimum(s + v["speed_tank"] * spd[k] * dt, L), s)

    runs = pd.DataFrame(dict(rep=ar, blue_lost=(~b_alive).astype(int), red_lost=(~r_alive).astype(int),
                             win=(~r_alive & b_alive).astype(int), timeout=(~done).astype(int),
                             minutes=t_end / 60.0, t_detect_blue_s=t_det_b, range_detect_blue_m=r_det_b,
                             t_detect_red_s=t_det_r, range_detect_red_m=r_det_r))
    for q, b in enumerate(BANDS):
        runs[f"blue_shots_{b}"], runs[f"blue_hits_{b}"] = sb_cnt[:, q], hb_cnt[:, q]
        runs[f"red_shots_{b}"], runs[f"red_hits_{b}"] = sr_cnt[:, q], hr_cnt[:, q]
    shots = pd.DataFrame({k: np.concatenate(x) if x else np.array([]) for k, x in shots.items()})
    return runs, shots


def generate(terrains, vignette, n_per_plan=800, n_plans=3, seed=20261129, params=PARAMS,
             temperature=0.5, n_per_plan_by=None, **sim_kw):
    """Run the hi-fi duel on each terrain over n_plans sampled Red plans, using the same Scenario
    construction as sim/vignettes.py run_vignette. terrains: {terrain_key: Terrain}.
    n_per_plan_by: optional {(terrain_key, plan): n} for unequal sampling (source 3); sim_kw go to
    simulate_plan. Returns (runs, shots) DataFrames keyed by terrain_key and plan."""
    if vignette.rung != 1:
        raise ValueError("the hi-fi duel models rung 1 only")
    v = values(params)
    all_runs, all_shots = [], []
    for ti, (tk, terrain) in enumerate(terrains.items()):
        for p in range(n_plans):
            sc = Scenario(terrain, vignette.cfg, DUEL, seed=p, placement_temperature=temperature)
            rng = np.random.default_rng([seed, ti, p])
            n_p = n_per_plan if n_per_plan_by is None else int(n_per_plan_by[tk, p])
            if n_p <= 0:
                continue
            runs, shots = simulate_plan(sc.tables(vignette.armor), n_p, rng, v, **sim_kw)
            for df in (runs, shots):
                df.insert(0, "plan", p)
                df.insert(0, "terrain_key", tk)
            all_runs.append(runs)
            all_shots.append(shots)
    return pd.concat(all_runs, ignore_index=True), pd.concat(all_shots, ignore_index=True)


def summarize(runs, vignette, source="hifi"):
    """Collapse per-replication rows into TableReference rows (one per terrain), with the same
    metric definitions as sim/vignettes.py _all_metrics."""
    rows = []
    for tk, g in runs.groupby("terrain_key", sort=False):
        n = len(g)
        row = dict(terrain_key=tk, rung=vignette.rung, armor=vignette.armor, recon=vignette.recon,
                   fires=vignette.fires, red_coa=vignette.red_coa, source=source, n=n)
        for m, x in (("p_win", g.win), ("blue_loss_frac", g.blue_lost), ("red_loss_frac", g.red_lost),
                     ("minutes", g.minutes)):
            x = np.asarray(x, float)
            row[m], row[f"{m}_var"] = float(x.mean()), float(x.var(ddof=1) / n)
        for b in BANDS:
            for side in ("blue", "red"):
                r, var = _ratio(g[f"{side}_hits_{b}"].to_numpy(float), g[f"{side}_shots_{b}"].to_numpy(float))
                if np.isfinite(r):
                    row[f"{side}_hit_{b}"], row[f"{side}_hit_{b}_var"] = r, var
        # hits with no recorded range (source 3) still count toward kill per hit
        hits_b = (g["blue_hits_total"] if "blue_hits_total" in g
                  else g[[f"blue_hits_{b}" for b in BANDS]].sum(1)).to_numpy(float)
        hits_r = (g["red_hits_total"] if "red_hits_total" in g
                  else g[[f"red_hits_{b}" for b in BANDS]].sum(1)).to_numpy(float)
        for m, num, den in (("blue_kill_per_hit", g.red_lost, hits_b), ("red_kill_per_hit", g.blue_lost, hits_r)):
            r, var = _ratio(np.asarray(num, float), den)
            if np.isfinite(r):
                row[m], row[f"{m}_var"] = r, var
        rows.append(row)
    return pd.DataFrame(rows)
