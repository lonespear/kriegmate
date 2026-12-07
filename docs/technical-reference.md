# Technical reference

The full specification of the model, the statistics, the calibration ladder and the brigade
engine. The project overview, the headline result and the verification status table are in the
[README](../README.md); the derivations are in
[Appendix A: mathematical methodology](appendix-a-methodology.md).

Every quantitative statement below names the script that produces it. Numbers marked
*(committed artifact)* are reproduced by a JSON file under `runs/`; numbers marked
*(not committed)* have to be regenerated with the command given.

## Contents

- [2. Repository layout](#2-repository-layout)
- [3. Ground: terrain acquisition and representation](#3-ground-terrain-acquisition-and-representation)
- [4. Scenario: placing both forces and routing Blue](#4-scenario-placing-both-forces-and-routing-blue)
- [5. Engine: the combat mechanics](#5-engine-the-combat-mechanics)
- [6. Parameters](#6-parameters)
- [7. Statistics](#7-statistics)
- [8. Calibration ladder](#8-calibration-ladder)
- [9. Sensitivity analysis: DOE, metamodel, Sobol](#9-sensitivity-analysis-doe-metamodel-sobol)
- [10. Discretization: tick and cell convergence](#10-discretization-tick-and-cell-convergence)
- [11. Reproducibility: seeds, substreams, manifests](#11-reproducibility-seeds-substreams-manifests)
- [12. Scripts](#12-scripts)
- [13. The app](#13-the-app)
- [14. Tests](#14-tests)
- [15. Known limits and findings](#15-known-limits-and-findings)
- [16. Roadmap](#16-roadmap)
- [17. References](#17-references)
- [18. Data attribution and licences](#18-data-attribution-and-licences)
- [19. Brigade against brigade](#19-brigade-against-brigade)
- [20. Adaptive plans: branches, sequels and battle drills](#20-adaptive-plans-branches-sequels-and-battle-drills)

---

## 2. Repository layout

```
app.py                    Streamlit app: company team (Ground / Results / Where losses happen / Playback)
app_brigade.py            Streamlit app: brigade vs brigade, nation pick, COA game
sim/
  units.py                unit types, Roster, rung rosters, default parameters
  terrain.py              Terrain grid, OSM + DEM fetch, rasterization, synthetic ground, LOS
  scenario.py             Red/SBF/OP placement, Blue routes, per-route LOS tables
  engine.py               the tick-based stochastic engagement engine, SimResult, substreams
  stats.py                intervals, sequential sampling, KN selection, survival, bands, shrinkage
  descriptors.py          terrain descriptors, terrain-space sampling, TerrainLibrary cache
  vignettes.py            the calibration ladder: rungs, free parameters, metrics
  calibrate.py            history matching, reference sources, stability/coverage/trend reports
  doe.py                  Latin hypercube design, GP metamodel, Sobol indices
  manifest.py             run manifests (code version, parameter hash, terrain snapshot)
  nations.py              notional equipment catalogs and brigade templates for US, CN, RU, IR;
                          the US has three brigade types (armored, Stryker, mobile)
  brigade.py              aggregate brigade engine: coarse ground, company entities, plans, fires, C2
  c2.py                   command-and-control profiles, decision graphs, latency, lineages (Artesh / IRGC)
scripts/
  headline.py             the README's worked result: one paired COA comparison with CRN
  convergence.py          tick/cell convergence sweep
  cell_size.py            SBF vs Maneuver at four cell sizes on six terrains (section 10.1)
  brigade_table.py        the six-pairing brigade table, every rate with an interval
  calibrate_ladder.py     climb the ladder on a sampled terrain library, write a report
  doe_sobol.py            sensitivity analysis for one rung
  rung_sensitivity.py     why a rung's parameters are or are not identified (one-at-a-time swings)
  compare_coas.py         ranking-and-selection over Blue COAs with a Red-plan outer loop
  brigade_run.py          one brigade pairing with intervals
  brigade_game.py         3x3 attacker/defender scheme game, LP solution, bootstrap value
  aggregation_check.py    same company fight in both engines; reports the aggregation gap
  rung5_calibrate.py      history-matches the aggregate kill-rate correction against the entity engine
  c2_sensitivity.py       Sobol indices of the five C2 factors on P(objective seized)
  freeze_demo_terrain.py  regenerate the committed demo ground and print its hashes
data/aggregation_correction.json   the shipped rung-5 fit (multipliers and residual gaps)
data/demo_terrain_*.npz   the frozen demo ground at 25 m and 12.5 m (hash-checked on load)
tests/                    pytest suite (engine, statistics, calibration, headless app)
data/reference_template.csv   column schema for real reference outcomes
notebooks/                the earlier lane-model notebook (no terrain), kept for the derivations
cache/terrains/           (created at run time) terrain library with descriptors and fetch dates
runs/                     committed result artifacts (headline, convergence, sobol_rung1,
                          brigade_table) plus their manifests; scripts write new outputs here
docs/                     technical-reference.md and appendix-a-methodology.md
requirements-lock.txt     exact versions the committed artifacts were produced with
```

Data flow: `terrain.py` produces a `Terrain`; `scenario.py` turns it and a `ScenarioConfig` into
per-unit route tables (`Scenario.tables(armor)`); `engine.simulate` runs replications on those
tables and returns a `SimResult`; `stats.py` turns results into intervals; the calibration and
DOE modules wrap `run_vignette` (scenario + engine on a rung roster) in loops over parameters and
terrains.

---

## 3. Ground: terrain acquisition and representation

### 3.1 The grid

`Terrain` is a square grid centred on the objective: `half` metres each way, `cell` metres per
cell (default 2000 m / 25 m, giving 160 × 160 cells). Local coordinates are metres east (x) and
north (y) of the objective; `xy_to_lonlat` / `lonlat_to_xy` use a local equirectangular
projection, accurate to well under a metre at these scales.

Per cell:

| Field | Meaning |
|---|---|
| `ground` | bare-earth elevation (m) |
| `surface` | ground + obstruction height: building height or 15 m canopy |
| `cls` | 0 Open, 1 Road, 2 Forest, 3 Building, 4 Water |
| `source`, `name`, `notes`, `fetched_at` | provenance for the manifest |

`Terrain.save(path)` / `Terrain.load(path)` write and read a compressed `.npz`.

### 3.2 Real ground (`osm_terrain`)

1. `geocode(query)` → Nominatim.
2. `fetch_dem(t)` → AWS Terrain Tiles (Terrarium PNG, zoom 13, about 19 m at mid latitudes),
   bilinearly resampled onto the grid.
3. `fetch_osm(t)` → one Overpass query for buildings, landuse/natural (wood, scrub, water),
   waterways, and highways with geometry.
4. `rasterize(t, elements)` classifies each way (`_classify`) and paints it:
   - buildings: polygon fill, height from `height`, `building:levels` × 3.2 m, or 6 m default
   - forest/scrub: polygon fill, 15 m canopy
   - water polygons and waterways (stroked 30 m wide, or from `width`)
   - roads stroked by class (motorway 24 m … tertiary 10 m, others 8 m); footways, paths and
     similar are skipped; **bridges** (`bridge=yes`) are painted over water so the routing graph
     sees a crossing.
   `fetched_at` is stamped with the UTC time of the fetch.

Multipolygon relations (courtyards, complex woods) are not handled; only ways are. See the
roadmap.

### 3.3 Synthetic ground (`synthetic_terrain`)

For offline work and for sampling the terrain space, `synthetic_terrain(half, cell, seed,
building_density, forest_share, relief, road_density, river)` generates a village around the
objective, a ridge and hills scaled by `relief`, wood blobs placed until `forest_share` of the
grid is forest, a north-south river with a road bridge, and a road network. The four named
settings are the knobs the terrain sampler turns (section 8.3). `demo_terrain()` is the default
offline valley used by the app and the tests; at its default size it is loaded from a committed
file (section 11).

**The same seed gives the same ground at every cell size.** Every random draw (wood centres,
radii and shapes, the number of extra roads, building positions) is made on a fixed 25 m
reference grid (`REF_CELL`), and only the rasterization uses the requested cell. Before
2026-11-29 the counts scaled with the number of cells, so a 12.5 m demo grid had three more roads
and its buildings in different places than the 25 m grid: a cell-size sweep compared different
ground, not the same ground at two resolutions. The 25 m ground is unchanged by the fix; the
12.5 m demo file was regenerated.

### 3.4 Line of sight (`los_fraction`)

`los_fraction(t, obs_xy, eye_h, tgt_xy, tgt_h, samples=160)` casts a ray from observer eye
height to each of several target heights (three per unit type: hull/turret for vehicles, prone /
kneeling / standing for dismounts), samples the surface along the ray, and returns the fraction
of target heights that clear every intermediate sample. That fraction is the **visible fraction**
used everywhere below: a 0.33 means one of three sample heights is visible, so a unit is
one-third exposed. A building's own footprint does not block a unit standing in it; Red in a
building fights from 3 m up (`BUILDING_FLOOR`).

**Sampling resolution.** Each ray is sampled at least every half cell
(`max(samples, ceil(2 d / cell))` points at the midpoints of equal steps), so a finer grid is
actually read at its own resolution; with a fixed 160 samples a 2 km ray on a 3.125 m grid
skipped four cells in five. Samples within `LOS_STANDOFF` = 18.75 m of either end (or 0.75 cell,
if larger) are ignored, so the ground under the observer's and target's own feet does not block,
and that standoff no longer shrinks as the cell does. On the 25 m grid with sight lines under
2 km (the demo's longest is 1996 m) both rules reproduce the old sampling exactly.

Cost: one ray per (observer point, target unit, target height). Scenario construction on the
default grid takes a few seconds, dominated by these rays, and grows with the number of
samples per ray at finer cells.

---

## 4. Scenario: placing both forces and routing Blue

`Scenario(terrain, cfg, roster=COMPANY, seed=0, placement_temperature=0.0, route_noise=0.0)`

### 4.1 `ScenarioConfig`

| Field | Default | Meaning |
|---|---|---|
| `bearing_deg` | 90 | direction from the objective toward Blue's start (0 = north) |
| `start_dist` | 1700 | Blue start line distance (m); must fit inside the area |
| `sbf_min`, `sbf_max` | 900, 1400 | ring (m from objective) searched for support-by-fire positions |
| `op_min`, `op_max` | 1000, 1500 | ring searched for scout observation posts |
| `dismount_dist` | 450 | infantry dismounts once its vehicle route is this close to the objective |
| `red_radius` | 300 | Red positions are chosen within this radius of the objective |
| `danger_close` | 250 | no fire mission on a Red unit closer than this to any Blue unit |
| `max_minutes` | 60 | time limit; replications still running are censored |

### 4.2 Red placement (`_place_red`)

Candidate cells are sampled within `red_radius` (up to 250 for AT teams, 250 within
min(`red_radius`, 180 m) for infantry). Each candidate is scored by the mean visible fraction
toward a fan of points along Blue's likely approach (six ranges × five bearings around
`bearing_deg`; AT teams look 600 m to `start_dist`, infantry 150–800 m). Infantry scores add
0.6 × (1 − concealment) so buildings and woods are favoured. Positions are then picked in score
order with a minimum spacing (60 m AT, 40 m infantry).

`placement_temperature` makes this stochastic: scores get `temperature × Gumbel` noise before
ordering, which is a Plackett–Luce sample over the good positions. Temperature 0 is the
deterministic best-scored plan; 0.5 (the app's multi-plan setting, and the calibration default)
draws a different plausible defense per seed. Running several seeds and concatenating results
averages over Red's plan instead of conditioning on one; see section 7.9.

### 4.3 Blue placement and routes

- **Start line:** `start_dist` out along the bearing, units spread laterally by
  `Roster.start_offsets()` (100 m between vehicles, 200 m between scouts).
- **Routes:** Dijkstra on an 8-connected grid graph with class-dependent costs
  (`VEH_COST` = open 1, road 0.7, forest 4, building ∞, water ∞; `INF_COST` = 1, 0.9, 1.5, 2.5,
  ∞). Bridges are road cells, so vehicles cross rivers there and nowhere else. `route_noise > 0`
  multiplies the cost grids by a smooth lognormal field so routes vary between seeds.
- **Tanks:** to the objective (Maneuver, Unsupported) or to a support-by-fire position (SBF).
- **Infantry:** vehicle route to `dismount_dist`, then the foot route to the objective; the
  hand-off index is stored so the engine knows when the unit is mounted (fights as IFV) or
  dismounted (fights as Inf team).
- **Scouts:** foot route to an observation post.
- **SBF and OP positions** (`_place_sbf_op`): candidates in the rings, scored by mean visible
  fraction of the Red positions plus a concealment bonus (0.2 SBF, 0.5 OP), picked with spacing
  (60 m, 150 m); one SBF position per tank, one OP per scout.

### 4.4 Route tables (`Scenario.tables(armor)`)

For each Blue unit and every cell of its route: position, cumulative distance, mounted flag,
speed factor (`VEH_SPEED` / `INF_SPEED` by class), concealment, distance to every Red unit,
visible fraction of each Red unit from there (`visR`), and visible fraction of the Blue unit from
each Red position (`visB`). The engine only interpolates along these tables; it never casts a ray
at run time, which is what makes 2000 replications take a couple of seconds.

---

## 5. Engine: the combat mechanics

Derivations for every mechanic are in Appendix A.1–A.7.

`simulate(tab, armor, recon, fires, red_coa, n, seed, P=None, red_trigger=600, n_log=20, tick_s=7.5)`

Time advances in ticks of `tick_s` seconds (default 7.5, see section 10). All `n` replications
run in lockstep as vectorized arrays. Each tick, for every live unit, in this order:

### 5.1 Movement intent

A unit moves if alive, not at its stop point, and not suppressed. In the Maneuver COA tanks
throttle so they do not outrun the slowest live infantry unit (stop point = own route length −
infantry's remaining distance). Speed per tick is `f · speed[type] · speed_fac(cell)`, with
`f = tick_s / 15`.

### 5.2 Exposure

A unit's exposure is the terrain visible fraction from the tables, times concealment of its cell
(open 1, forest 0.5, building 0.35), times 0.5 if suppressed (it goes to ground). Red in a
prepared position additionally has posture exposure `red_posture` (0.6). These products give
`visR[i, j]` (Red j as seen by Blue i) and `visB[i, j]` (Blue i as seen by Red j), each in [0, 1].

### 5.3 Detection

A persistent per-pair detection with a per-tick hazard

```
rate = sensor[shooter] · signature[target] · vis · (1 + φ_fire · target_fired_last_tick)
       · (1 + μ_move · target_moving)        [Red detecting Blue only]
       · (1000 / max(D, 50))²  · k_det
P(detect this tick) = 1 − exp(−f · rate)
```

Detections are dropped when either unit dies. **Information sharing:** with a live scout and
`recon=True` the whole Blue force sees the union of detections (the "net"); otherwise a unit sees
its own detections plus those of Blue units within 150 m. Red always shares (a prepared defense
with wire and radios).

### 5.4 Target selection: random-utility multinomial logit

Each shooter chooses among its detected, in-range, visible, killable targets plus a hold-fire
option, by Gumbel-max sampling (`gumbel_choice`), which is exactly a multinomial logit:

```
V_target = log( P_H · P_K · value[target] ) + b_threat · [target shot at me last tick]
V_hold   = v0 + dv0_supp · [I am suppressed]    (+ a large constant for scouts, who never shoot,
                                                 and for Red in a Late COA before the trigger)
P(choose k) ∝ exp(λ · V_k),   λ = lam_blue or lam_red, × lam_supp if suppressed
```

`choice_prob` reports the model probability of the option actually chosen; the playback tab shows
it for every shot in the logged replications.

**Red COAs.** `Early`: Red engages whenever it has a shot. `Late`: Red holds fire until any Blue
unit is within `red_trigger` metres, then the ambush is sprung for that replication.

### 5.5 Hit probability: circular-normal aim error

```
σ² = D² · (θ0² + θs² · shooter_moving + θt² · target_moving) · (1 + κ_supp · shooter_suppressed)
P_H = 1 − exp( − vis · A / (2π σ²) )
```

`A` is the target's presented area at full exposure; multiplying by the visible fraction `vis`
shrinks the target rather than the shot. `test_hit_prob_matches_brute_force` checks this against
a two-dimensional normal draw. Kill given hit is `PK[shooter, target]`; `RMAX` caps range.

### 5.6 Fire, suppression, ammunition

A chosen target is fired on with probability `fire_rate[type]` per 15 s (rescaled to the tick).
A non-killing shot suppresses with probability `p_supp[shooter] · exp(−D/1000) · supp_vuln[target]`.
Suppression lasts `supp_ticks_direct` (2 × 15 s) and blocks movement, raises dispersion, raises
the hold-fire utility, and lowers λ. Both sides resolve simultaneously within a tick. Red AT
teams carry 3 missiles.

### 5.7 Indirect fires

With `fires=True`, each tick a fire mission happens with probability `p_mission_recon` (net up)
or `p_mission_norecon` (net down), against a uniformly chosen Red unit that some Blue unit has
detected and that is outside `danger_close` of every Blue unit. The mission kills with
`fires_kill` (0.08) and suppresses with `fires_supp` (0.85) for `supp_ticks_fires` (4 × 15 s).
Recon therefore raises the mission rate and widens the candidate list: that is the modelled
recon × fires synergy.

### 5.8 Breakpoints and outcomes

Each replication draws a breakpoint for each side from `Beta(bp_blue)` / `Beta(bp_red)` on the
fraction of fighting units lost (scouts do not count). When a side's losses reach its
breakpoint the replication ends; if both break in the same tick it is scored as a Blue failure.
`SimResult.cause` records 0 = time limit (censored), 1 = Blue broke, 2 = Red broke.

### 5.9 `SimResult`

| Field | Shape | Meaning |
|---|---|---|
| `win`, `timeout` | (n,) | Red broke first; time limit reached |
| `blue_losses`, `red_losses` | (n,) | units lost |
| `minutes` | (n,) | decision time (time limit if censored) |
| `cause` | (n,) | 0 censored, 1 Blue broke, 2 Red broke |
| `blue_strength`, `red_strength` | (n, T+1) | fighting units alive per tick |
| `blue_killed`, `red_killed` | (n, NB) / (n, NR) | which units died |
| `death_xy`, `death_rep` | (m, 2), (m,) | where Blue units died, and in which replication |
| `blue_shots`, `blue_hits`, `red_shots`, `red_hits` | (n, 3) | direct-fire counts by range band (<500, 500–1000, >1000 m) |
| `frames`, `events` | | replay snapshots and the annotated shot log for the first `n_log` replications |
| `tick_s`, `ticks`, `n_plans` | | resolution, ticks run, Red plans pooled |

`concat_results([...])` stacks results from runs on different Red plans (section 7.9), keeping
the replay from the first.

### 5.10 Rosters

`Roster(name, btype, rtype)` fixes the array shapes. Units a COA omits (no scouts without recon,
no infantry in Unsupported) start the run dead so shapes, and therefore random-number streams,
never change between COAs. The four rung rosters:

| Rung | Name | Blue | Red |
|---|---|---|---|
| 1 | `DUEL` | 1 tank | 1 AT team |
| 2 | `SECTION` | 2 tanks, 2 inf teams | 1 AT team, 2 inf teams |
| 3 | `PLATOON` | 2 tanks, 4 inf teams, 1 scout | 2 AT, 4 inf |
| 4 | `COMPANY` | 4 tanks, 6 inf teams, 2 scouts | 4 AT, 6 inf |

`make_roster(name, tanks, inf, scouts, at, rinf)` builds others.

---

## 6. Parameters

`default_params()` returns one dict. Per-tick quantities are stated for a **15 s tick**; the
engine rescales them to whatever `tick_s` it runs at (probabilities as `1 − (1 − p)^f`, hazards
and speeds by `f`, durations by `1/f`). Type index: 0 Tank, 1 IFV (mounted inf), 2 Inf team,
3 Scout, 4 Red AT team, 5 Red inf team.

| Key | Type | Default | Role |
|---|---|---|---|
| `area` | per type, m² | 6, 6, 1, 1, 1, 1 | presented area at full exposure |
| `theta0` | per type, rad | 3e-4, 8e-4, 2e-3, 2e-3, 4e-4, 2e-3 | stationary aim dispersion |
| `theta_s` | per type, rad | 5e-4, 1e-3, 4e-3, 4e-3, 4e-3, 4e-3 | added when the shooter moves |
| `theta_t` | per type, rad | 1e-3 ×4, 3e-4, 1e-3 | lead error vs a moving target |
| `sensor` | per type | .5, .4, .8, 2, .8, .6 | detection hazard multiplier (as shooter) |
| `signature` | per type | 1, 1, .5, .2, .3, .3 | detection hazard multiplier (as target) |
| `fire_rate` | per type, per 15 s | .6, .6, .8, .5, .3, .8 | P(ready to fire) |
| `p_supp` | per type | .4, .4, .3, .1, .1, .3 | suppressiveness of a non-killing shot |
| `supp_vuln` | per type | .1, .1, 1, 1, 1, 1 | susceptibility to suppression |
| `value` | per type | 1, .9, .5, .4, 1, .6 | target value in the choice model |
| `speed` | per type, m per 15 s | 75, 75, 20, 15, 0, 0 | open-ground speed |
| `ammo` | per type | ∞ except AT 3 | rounds |
| `PK` | 6×6 | see `units.py` | kill given hit, shooter × target |
| `RMAX` | 6×6 m | tank 2500, IFV 1500, inf 500, scout 400, ATGM 2500, RPG 300, small arms 500 | max range |
| `lam_blue`, `lam_red`, `lam_supp` | | 4, 3, 0.3 | choice rationality; multiplier when suppressed |
| `v0`, `dv0_supp`, `b_threat` | | log 0.01, 3, 1 | hold-fire utility, its bump when suppressed, threat weight |
| `kappa_supp` | | 3 | dispersion multiplier (1 + κ) when suppressed |
| `mu_move`, `phi_fire` | | 1, 5 | detection bonus for moving / firing targets |
| `k_det` | | 1 | global detection scale |
| `red_posture` | | 0.6 | exposure of a prepared position |
| `supp_ticks_direct`, `supp_ticks_fires` | 15 s ticks | 2, 4 | suppression duration |
| `p_mission_recon`, `p_mission_norecon` | per 15 s | .5, .2 | fire-mission probability |
| `fires_supp`, `fires_kill` | | .85, .08 | mission effects |
| `bp_blue`, `bp_red` | Beta(a, b) | (10, 10), (11, 9) | breakpoint on fraction lost |

`copy_params(P)` deep-copies the arrays; `vignettes.apply_theta` writes calibration values in.

---

## 7. Statistics

Derivations and the reasons for each estimator are in Appendix A.8–A.12 and A.18.

All in `sim/stats.py`. One replication is one observation. Nothing here corrects for the fact
that the parameters are notional: intervals describe simulation error, and, in the calibration
tools, parameter uncertainty inside the NROY region. They never describe model error.

### 7.1 Proportions: Wilson score interval (`wilson`)

Used for P(win) and every other proportion. Stays in [0, 1] and keeps its coverage near 0 and 1,
where the Wald interval collapses (a 0/200 result gets [0, 0.019], not [0, 0]).

### 7.2 Means, paired differences, ratios (`mean_ci`, `paired_ci`, `ratio_ci`)

Normal intervals on means (n ≥ 200 in the app). Paired differences between COAs use the
per-replication difference, which is where common random numbers pay off. The exchange ratio
(Red losses / Blue losses) is a ratio of means with a delta-method interval, including the
covariance between numerator and denominator.

### 7.3 Common random numbers and the CRN diagnostic (`crn_gain`)

Two COAs run with the same seed on the same roster consume identical random numbers in
identical order (section 11). `crn_gain(a, b)` reports the achieved correlation between their
per-replication outcomes and the ratio of paired-difference variance to what independent runs
would give. The app prints both: a correlation of 0.6 means the paired comparison needed 2.5×
fewer replications than an independent one.

### 7.4 Curves: pointwise and simultaneous bands (`band`, `sup_t_band`)

Strength-over-time curves get pointwise 95% bands by default. The app's toggle switches to a
**sup-t bootstrap band** that covers the whole mean curve at once with 95% confidence
(bootstrap the maximum standardized deviation over time; the band is wider by that quantile
instead of 1.96). Use the simultaneous band when the claim is about the curve ("Blue strength
stays above Red's throughout") rather than one time point.

### 7.5 Sequential sampling (`n_for_half_width`, `run_until`)

`n_for_half_width(h)` gives the worst-case replications for a Wald half-width `h` on a
proportion. `run_until(sampler, h)` keeps drawing batches until the observed half-width is at
or below `h`. Stopping on the observed half-width makes the final interval slightly optimistic;
the bias is negligible for the 200-replication minimum enforced (Law, *Simulation Modeling and
Analysis*, sec. 9.4).

### 7.6 Ranking and selection: Kim–Nelson (`kn_select`)

When the question is "which COA is best", pairwise intervals are the wrong tool: eight COAs give
28 comparisons and the winner's interval is biased upward by selection. `kn_select` implements
the fully sequential indifference-zone procedure of Kim & Nelson (2001): after `n0`
replications per system it computes pairwise difference variances, then adds one replication at
a time to the survivors and eliminates any system that falls below another by more than a
shrinking continuation region. It guarantees P(correct selection) ≥ 1 − α whenever the best
beats every other by at least δ, and it spends replications where the contest is close.
`scripts/compare_coas.py` runs it over the eight Blue COAs. `test_kn_selects_best_system`
checks it on known Gaussian systems.

### 7.7 Survival analysis with censoring (`kaplan_meier`, `aalen_johansen`)

Replications that reach the time limit are **censored**, not failures. Time-to-decision curves
therefore use Kaplan–Meier (with Greenwood errors). Since a fight can end two ways (Blue broke,
Red broke) that compete, the app's "How the fights end" chart uses the Aalen–Johansen
cumulative incidence estimator: the share of fights that have ended each way by time t,
accounting for censoring and for the competing ending. Treating a competing event as censoring
would overstate both incidences. Both are tested against exponential truths.

### 7.8 Heatmap shrinkage (`shrink_rates`)

Per-cell death rates on the loss map are noisy where few deaths occurred. `shrink_rates(x, n)`
fits a beta-binomial prior across cells by a weighted method of moments (DerSimonian–Laird
form) and returns posterior means and 90% intervals. Cells with a handful of deaths are pulled
toward the overall rate; cells with many keep their raw rate. The map's weights are these
posterior means, so hot spots reflect where losses concentrate rather than where noise landed.

### 7.9 The Red-plan outer loop

A fixed defense makes every result conditional on one plan Red may not choose. The app's
"Red plans sampled" control and `run_vignette` build several `Scenario`s with
`placement_temperature = 0.5` and different seeds, run the same COA on each with a
plan-specific seed, and concatenate (`concat_results`). Intervals then include Red-plan
variation. With the outer loop the pairing across COAs is still exact within each plan, so CRN
holds.

### 7.10 The zero-sum COA game: LP value and bootstrap (`solve_zero_sum`, `bootstrap_game_value`)

`stats.solve_zero_sum` solves the Blue-vs-Red zero-sum matrix game by linear programming and
returns the value and both minimax mixes; `bootstrap_game_value` resamples the replications
behind each payoff cell to put an interval on the value. This came from the lane-model notebook
in `notebooks/` and now drives the brigade 3x3 scheme game (`scripts/brigade_game.py`,
section 19.5). It is **not yet wired to the company-team app**, where the natural Red strategy
set is the sampled-defense outer loop of 7.9; that is the open item in section 16.
Derivation: Appendix A.18.

---

## 8. Calibration ladder

The mathematics of history matching, sampling, coverage and identifiability is in Appendix A.13–A.15.

The parameters in section 6 are notional. The ladder is how they stop being notional: calibrate
the mechanics where they can be observed, small first, freezing what each rung learns before
climbing.

### 8.1 Rungs

| Rung | Engagement | Free parameters (`vignettes.FREE`) | Prior range | What identifies them |
|---|---|---|---|---|
| 1 | tank vs AT team | `theta0_tank`, `theta0_at` (log), `pk_tank_at`, `pk_at_tank` | 1.5e-4–8e-4, 2e-4–1.5e-3 rad; 0.4–0.9, 0.3–0.85 | hit fraction by range band (dispersion), kills per hit (P_K) |
| 2 | section vs team, Early and Late Red | `lam_blue`, `lam_red`, `k_det` (log), `b_threat`, `pk_inf_rinf`, `pk_rinf_inf` | 1–8, 1–8, 0.4–2.5, 0–2.5, 0.3–0.7 ×2 | time to decision, loss fractions; λ and threat weight need choice data (see 15) |
| 3 | platoon vs squad, SBF/Maneuver × fires | `kappa_supp`, `supp_scale` (log), `fires_supp`, `bp_blue_mean`, `bp_red_mean` | 1–6, 0.5–1.5, 0.5–0.95, 0.3–0.7, 0.35–0.75 | outcome and duration differences between fires on/off, loss fractions at decision |
| 4 | company team, all 8 COAs, Late Red | `p_mission_recon`, `phi_fire` (log) | 0.2–0.8, 1–10 | recon × fires interaction |

`ParamSpec(name, lo, hi, log)` maps a unit-cube coordinate to a natural value; `SETTERS` writes
each name into the parameter dict (breakpoint means become `Beta(20m, 20(1−m))`). Everything
not in a rung's `FREE` list is fixed at its default or at the value fixed by a lower rung.

### 8.2 Vignettes and metrics

`rung_vignettes(rung, half)` returns the standard vignette set per rung (`Vignette(rung, armor,
recon, fires, red_coa, cfg, red_trigger)`), with geometry from `rung_config` scaled to the rung
(start 900 / 1100 / 1300 / 1500 m, Red radius 60 / 120 / 200 / 300 m, 30 or 60 minute limit).
`run_vignette(terrain, vig, P, n, seed, n_plans=3, temperature=0.5)` runs it over three sampled
Red plans.

`metrics_of(result)` returns, and `metric_vars` gives the Monte Carlo variance of:

| Metric | Definition |
|---|---|
| `p_win` | mean of `win` |
| `blue_loss_frac`, `red_loss_frac` | mean fraction of the starting fighting units lost |
| `minutes` | mean decision time |
| `blue_hit_<band>`, `red_hit_<band>` | hits / shots in each range band (ratio of means, delta-method variance); NaN if fewer than 5 shots in the band |
| `blue_kill_per_hit`, `red_kill_per_hit` | enemy losses / own hits |

The band and kills-per-hit metrics exist because the first version of the duel could not
separate dispersion from lethality: with only outcome metrics the NROY box did not shrink at
all. Hit fractions by range identify θ; kills per hit identify P_K.

### 8.3 Terrain sampling with a holdout

"Tuned across varied terrain" must be testable, so terrains are chosen, not hand-picked.

- `descriptors.describe(terrain)` computes seven numbers: building density, forest share, road
  density, water share, relief (5th–95th percentile elevation spread), and openness at 500 m and
  1500 m (mean visible fraction between random point pairs at that separation, dismount heights).
- `synthetic_design(k)` draws a Latin-hypercube sample of generator settings (log scale on
  densities) over `SYNTHETIC_RANGES`; for real ground, build the candidate pool from a list of
  `dict(kind="osm", lat0, lon0, half, cell)` specs instead.
- `select_terrains(vectors, k, holdout_frac=0.2)` runs k-means on the standardized descriptors,
  picks the terrain nearest each centroid, and holds out the picks farthest from the centre of
  the set, so the holdout tests extrapolation rather than memorization.
- `TerrainLibrary(root)` caches terrains as `.npz` with descriptors, source, and `fetched_at` in
  `index.json`, keyed by a hash of the spec.

### 8.4 History matching (`calibrate.history_match`)

History matching (Craig et al. 1997; Vernon, Goldstein & Bower 2010) rules out the parameter
settings that cannot reproduce the reference outcomes instead of hunting for one best fit, which
suits a noisy simulator with few runs and possibly non-identifiable parameters. For each
candidate θ, terrain, vignette, and metric:

```
I(θ) = |E[f(θ)] − z| / sqrt( Var_mc + Var_ref + Var_disc )
```

with `Var_mc` the simulator's Monte Carlo variance at θ, `Var_ref` the reference's, and
`Var_disc` the model-discrepancy variance you tolerate (`disc_frac` of the reference value plus
0.02 absolute for proportions, 0.1 minute for times; `--disc-frac`, `--disc-abs`).

**Cutoff rule.** θ is **not ruled out yet (NROY)** when its implausibilities pass a cutoff rule
built so the true parameters are ruled out at most `alpha` (default 0.05) of the time, however
many outputs there are (`implausibility_cutoff`, `rule_statistic`, `--rule`):

| rule | rules θ out when | false rejection of the truth |
|---|---|---|
| `bonferroni` (default) | max I > max(3, z₁₋α/(2n)): 3.23 at n = 40, 3.39 at 72, 3.45 at 88 | ≤ α under any dependence between outputs |
| `kth` | the k-th largest I > 3, k the smallest with P(Bin(n, 0.0027) ≥ k) ≤ α (k = 2 at n = 40–88) | α if outputs are independent; more if they move together |
| `max3` | max I > 3 (the rule used until 2026-11-29) | 1 − 0.9973ⁿ: 0.10 at n = 40, 0.18 at 72, 0.21 at 88 |

The old rule applied a single-output three-sigma cut to the largest of up to 88 outputs, so it
ruled out the truth one time in five at rung 2. Appendix A.13 has the derivation.

**Minimum-count screen.** Every rule above assumes that each I, at the true parameters, is close
to the absolute value of a standard normal. For a hit rate that holds only when the run sees
enough hits and enough misses. Beyond 1000 m a rung-2 section fires about 18 shots in 300
replications and hits 2 or 3 of them: the estimate is lumpy and skewed, and its delta-method
variance is itself noisy (exactly zero when every shot hits). So a ratio output (hit rate by band,
kills per hit) is left out of the match when a run of `n_reps` replications, at the reference's
own rates, would expect fewer than `min_count` (default 10) hits or fewer than 10 misses; for
kills per hit, fewer than 10 kills or 10 hits. This is the usual "np ≥ 10 and n(1 − p) ≥ 10"
rule for the normal approximation to a proportion (`screened_out`, `MIN_COUNT`,
`--min-count`, 0 turns it off). The set of outputs depends only on the reference and `n_reps`,
so every candidate is scored on the same outputs, and raising `n_reps` brings outputs back. A
`SyntheticReference` supplies the counts itself (`vignettes.metric_counts`); a `TableReference`
needs `<metric>_num_per_rep` and `<metric>_den_per_rep` columns for the screen to act, and uses
every output without them. Held-out coverage applies the same screen.

**Waves.** Each wave samples a Latin hypercube inside the current box (the first wave inside the
prior), evaluates every output's I with `point_implausibilities`, applies the rule, and shrinks
the box to the hull of the NROY points (never below `shrink_floor` per side). Seeds are
`SeedSequence` entropy lists (seed, rung, wave, point), so no two points or waves share draws.

**An empty wave stops the climb.** If no candidate passes, `history_match` raises
`NoPlausibleParameters` naming the rung, wave, smallest statistic reached, the cutoff, and the
outputs worst at the best candidate. `calibrate_ladder.py` writes that to `stopped.json` and exits
with status 2. Until 2026-11-29 the code kept the best 20% and carried on, which hides a model or
variance problem behind a box that looks like an answer.

**The ladder carries a pool, not a point.** `run_ladder(rungs, terrains, reference, ...)`
climbs: at each rung only that rung's `FREE` parameters are sampled, and every candidate is
paired with a row drawn from the pool of NROY vectors left by the rungs below
(`history_match(..., carry=(names, pool))`). The NROY joint vectors of every wave become the next
rung's pool (`pool_from_waves`), so lower-rung uncertainty and correlations travel up the ladder.
`state.P` is the pool row with the smallest rule statistic (for the app and any single-point use),
`state.fixed` records each parameter's pool range, and `save_state` writes `state.json` with the
pool. Until 2026-11-29 each rung passed up only the centre of its box, as if the lower rungs
were known exactly.

**Resuming and running in parallel.** `run_ladder(..., start=state)` climbs on top of a saved
lower-rung run instead of starting from the defaults: it takes the saved pool, waves and fixed
ranges and carries them up (`load_state(path)` reads a `state.json` back;
`calibrate_ladder.py --resume-from runs/ladder_rung12/state.json`). The saved run must use the
same terrains and seed. Points are scored by `evaluate_points`, which hands each point its own
seed and, with `n_jobs > 1` (`--jobs`), spreads the points over worker processes; the numbers do
not depend on the number of workers (`test_points_give_the_same_numbers_in_parallel`). The truth
check draws its fresh references inside the workers too.

`truth_rejection(P_true, rung, ...)` checks the rule against a synthetic truth: it runs the
simulator at the true parameters `k` times with fresh seeds, and reports mean I² (≈1 when the
denominator is right) and how often each rule rules the truth out
(`calibrate_ladder.py --truth-check K [--truth-disc none]`).

`nroy_samples(wave, specs, k)` draws parameter vectors from a wave's box; prediction now uses the
pool instead (section 8.6).

### 8.5 Reference sources

- `SyntheticReference(P_true, n=1500)`: the engine itself at hidden parameters, run at high
  replication count and cached per (terrain, vignette). A stand-in for a higher-fidelity model,
  and the way the pipeline is tested: the truth must land inside the NROY box.
- `TableReference(df)`: a table with columns
  `terrain_key, rung, armor, recon, fires, red_coa, <metric>, <metric>_var, ...`
  (see `data/reference_template.csv`). Any metric column may be omitted; missing metrics are
  skipped. Variances are the reference's own uncertainty: for instrumented data, the sampling
  variance of the observed rate; for a higher-fidelity model, its Monte Carlo variance.

To use real data: build one row per (terrain, vignette) from NTC/JRTC/JMRC instrumented
engagements or OneSAF/JCATS runs of the same vignettes, key the terrains to entries in the
terrain library (fetch the real ground for the training area), and run
`scripts/calibrate_ladder.py --reference your.csv`.

### 8.6 Stability, coverage, and error-trend diagnostics

"Stabilized" is defined, not felt:

- `stability_report(waves)`: per parameter, NROY width first vs last wave, centre shift, and
  the overlap between the last two waves' ranges. Flagged stable when overlap > 0.7 and the
  width stopped shrinking (last / first > 0.5).
- `coverage_report(state, ...)`: on **held-out** terrains, predict each reference output with
  `k_theta` draws from the final pool of NROY vectors plus Monte Carlo and reference noise, form the
  central 90% prediction interval, and report the fraction of reference outputs it covers.
  Target: close to 0.90. Much lower means the model or its discrepancy term is wrong; much
  higher means the NROY region is too loose to be useful.
- `error_trend(rows, descriptors)`: regress prediction error on each terrain descriptor. A
  significant slope means the error depends on the kind of ground; parameter tuning cannot fix
  that, a mechanic is missing. Needs at least two held-out terrains with different descriptors.

Identifiability is read off the NROY volume: a box that stays near the prior volume after
several waves means those outputs do not constrain those parameters.

### 8.7 What the demo run showed

Rerun on 2026-11-29 after the three history-matching fixes (cutoff rule, pool carried up, stop on
empty) and the minimum-count screen. The reference is produced by this same engine at hidden parameters, so a successful
recovery validates the calibration pipeline, not the combat model.

`python scripts/calibrate_ladder.py --rungs 1 2 --truth-check 20 --out runs/ladder_rung12`
(defaults: six candidate terrains, five kept, four training and one held out; 300 replications,
40 points per wave, two waves, Bonferroni rule at alpha = 0.05, minimum count 10). Committed as
`runs/ladder_rung12/` (state with the pool, recovery, stability, coverage, truth check, log,
manifest).

- Rung 1 (31 of 40 outputs after the screen, cutoff 3.15): 11/40 then 34/40 points NROY; box
  volume 0.183 → 0.159 of the prior. All four truths inside the pool.
- Rung 2 (80 of 88 outputs, cutoff 3.42), carrying 45 rung-1 vectors: 31/40 and 24/40 NROY; box
  volume 0.82 → 0.60. 55 joint vectors in the final pool, all ten truths inside its ranges. `lam_blue`,
  `lam_red`, `k_det` and `b_threat` span nearly their whole priors: aggregate outcomes do not
  identify the targeting parameters (section 15).
- Held-out 90% coverage: 0.97 over 30 outputs on one held-out terrain. Above 0.90, which says
  the predictive intervals are wide, as expected when four parameters span their priors.
- Error trend: not computable with one held-out terrain (needs ≥ 2).

**False rejection of the truth.** `--truth-check K --truth-disc none --truth-only` runs the
simulator K times at the hidden truth with fresh seeds and no discrepancy term, so each I should
behave like |N(0, 1)|. With `--truth-fresh-ref` each check also draws a new synthetic reference,
which measures the rule's marginal rate (the one alpha refers to); without it every check is
scored against the same reference draw, which is the position of anyone with one real data set.
K = 100 unless marked, 300 replications per output, reference 900:

| rung | screen | outputs | reference | mean I² | max I > 3 (old) | Bonferroni (default) | k-th largest |
|---|---|---|---|---|---|---|---|
| 1 | none | 40 | one draw | 0.97 | 10/100 | 4/100 | 1/100 |
| 1 | min count 10 (default) | 31 | one draw | 1.04 | 8/100 | 4/100 | 1/100 |
| 2 | none | 88 | one draw | 1.08 | 33/100 | 13/100 | 15/100 |
| 2 | none | 88 | fresh each check | 0.99 | 24/100 | 10/100 | 13/100 |
| 2 | min count 10 (default) | 79 | one draw | 0.99 | 14/100 | **5/100** | 7/100 |
| 2 | min count 10 (default) | 80 | fresh each check | 0.95 | 15/100 | **7/100** | 8/100 |
| 2 | min count 10 (default) | 79 | fresh each check, K = 300 | 0.98 | 46/300 | **22/300** | 16/300 |
| 2 | min count 20 | 78 | fresh each check, K = 300 | 0.98 | 44/300 | 21/300 | 15/300 |
| 2 | min count 30 | 76 | fresh each check, K = 300 | 0.97 | 40/300 | 19/300 | 14/300 |

Unscreened runs are committed as `runs/truth_check_rung1.json`, `runs/truth_check_rung2.json`
and `runs/truth_check_rung2_fresh.json`; screened runs as `runs/truth_check_rung1_screened.json`,
`runs/truth_check_rung2_screened.json`, `runs/truth_check_rung2_fresh_screened.json` and
`runs/truth_check_rung2_fresh300_screened.json`, and the three K = 300 settings together in
`runs/truth_check_rung2_fresh300_mincount.json` (the 20 and 30 runs split into three pieces of 100
with `--truth-first`); all with logs. (Rerun the unscreened rows with
`--min-count 0`.)

- **Rung 1: the fix works.** The old rule's 10/100 matches 1 − 0.9973⁴⁰ = 0.10; Bonferroni gives
  4/100.
- **Rung 2: the minimum-count screen removes most of the excess but not all of it.** Without it,
  Bonferroni ruled the truth out 13 times in 100 against one reference draw and 10 with a fresh
  reference each check. Mean I² was close to 1, so the denominators were right on average and the
  excess was in the tails: hit rates beyond 1000 m (and Red's near-certain hits at 500–1000 m)
  rest on 2 or 3 expected hits or misses per 300 replications, where the normal approximation
  behind the delta-method variance fails (section 8.4). The screen leaves those 8–9 outputs out
  (79 or 80 of 88 remain). Bonferroni then rules the truth out 5/100 against one draw, and
  22/300 = 7.3% over 300 fresh references (95% Wilson interval 4.9–10.9%; one-sided binomial
  test against 5%, p = 0.05). So the rate is down from 10–13% to about 7%, not yet to 5%.
- **The rest is not from sparse counts.** Raising the minimum count to 20 or 30 drops only one
  to three more outputs and moves the rate to 21/300 and 19/300. The remaining exceedances are
  spread over P(win), kills per hit and short-range hit rates, outputs with plenty of events. The
  likeliest cause is that a few outputs' delta-method or binomial variances are somewhat too
  small (the earlier per-output diagnostic found ratios of empirical to estimated variance up to
  1.35; an output whose variance is 1.35 times its estimate exceeds the 3.42 cutoff about five
  times as often as it should). That is a hypothesis, not yet checked. The k-th-largest rule
  happens to land on 5% here (16/300), but it assumes independent outputs, so it is not a fix.
- **Default kept at 10.** Higher counts throw away information for little gain.
- **Rung 1 is unchanged at 4/100.** The screen drops 9 of its 40 outputs (short-range hit rates,
  where the duel's few close shots almost always hit).
- **The default discrepancy term hid all of this.** With the default discrepancy (5% of the
  reference plus 0.02) mean I² falls to 0.17–0.34 and no rule rejects the truth in 20 checks
  (k = 20 checks in `runs/ladder_rung12/truth_check.json`).

#### Rungs 3 and 4 (2026-12-01)

`python scripts/calibrate_ladder.py --rungs 3 4 --resume-from runs/ladder_rung12/state.json --reps 300 --design 40 --waves 2 --jobs 4 --out runs/ladder_rung34`
(commit `f0afb96`). The climb starts from the frozen rung 1–2 pool (55 vectors) and the same six
candidate terrains, four for training and one held out. The synthetic truth for the new
parameters is `kappa_supp` 3, `supp_scale` 1, `fires_supp` 0.85, `bp_blue_mean` 0.5,
`bp_red_mean` 0.55, `p_mission_recon` 0.5, `phi_fire` 5. Committed as `runs/ladder_rung34/`
(state with the pool, recovery, stability, coverage, error trend, log, manifest, and the
sensitivity check below).

- Rung 3 (cutoff 3.65), carrying 55 rung 1–2 vectors: 16/40 then 19/40 points NROY; box volume
  0.388 → 0.213 of the prior; 35 joint vectors in the pool.
- Rung 4 (cutoff 3.82; the screen drops 10 outputs, all hit rates beyond 1000 m), carrying those
  35: 28/40 and 30/40 NROY; box volume 0.96 → 0.907; 58 joint vectors in the final pool.
- All 17 truths lie inside the final pool's ranges. Held-out 90% coverage 0.97 over 136 outputs;
  error trend 0 flags in 55 regressions.

**What is identified.** Unit width is the pool's range on the prior's 0–1 scale (1 = no
information):

| parameter | rung | after rung 2 | after rung 4 |
|---|---|---|---|
| `theta0_tank`, `theta0_at` | 1 | 0.61, 0.69 | 0.61, 0.54 |
| `pk_tank_at`, `pk_at_tank` | 1 | 0.64, 0.50 | 0.54, 0.47 |
| `lam_blue`, `lam_red` | 2 | 0.95, 0.99 | 0.77, 0.94 |
| `k_det`, `b_threat` | 2 | 0.98, 0.97 | 0.87, 0.96 |
| `pk_inf_rinf`, `pk_rinf_inf` | 2 | 0.95, 0.96 | 0.92, 0.76 |
| `kappa_supp`, `supp_scale`, `fires_supp` | 3 | | 0.89, 0.92, 0.92 |
| `bp_blue_mean`, `bp_red_mean` | 3 | | 0.62, 0.69 |
| `p_mission_recon`, `phi_fire` | 4 | | 0.97, 0.99 |

Only the two breakpoint means are pinned down, and only partly. The three suppression
parameters and both rung 4 parameters span nearly their whole priors. The lower rungs tightened a
little as the bigger fights ruled out more joint vectors, most for `pk_rinf_inf` (0.96 → 0.76),
`lam_blue` (0.95 → 0.77) and `theta0_at` (0.69 → 0.54); nothing moved outside its rung 1–2 range.

**Why, from a sensitivity check.** `python scripts/rung_sensitivity.py --rung R --reps 600`
(commit `a0cd634`) sets every parameter to the truth, swings one free parameter from the bottom
of its prior to the top, and reports how far each outcome moves in standard errors, on every
vignette of the rung (terrain t0, `runs/ladder_rung34/sensitivity_rung{3,4}.json`). Largest
|z| over vignettes and outcomes:

| parameter | largest \|z\| | largest move |
|---|---|---|
| `bp_red_mean` | 24.9 | Red loss fraction +0.29, P(win) −0.25 |
| `bp_blue_mean` | 13.6 | P(win) +0.34 |
| `p_mission_recon` | 3.5 | P(win) +0.08, only with recon and fires both on |
| `kappa_supp` | 3.1 | P(win) +0.09 |
| `phi_fire` | 1.6 | P(win) +0.04, SBF without recon only |
| `supp_scale` | 1.3 | +0.24 minutes |
| `fires_supp` | 0.3 | none |

A full-prior swing of the suppression, fires and detection-bonus parameters moves no outcome by
much more than the 3.65–3.82 cutoff, and the default discrepancy tolerance (5% plus 0.02) widens
the denominator further. So no number of waves will narrow them at 300 replications on these
vignettes; they need vignettes where they matter more, or more replications. The breakpoints
move outcomes by 10–25 standard errors but still keep 0.6–0.7 of their prior, because a low
breakpoint can be offset by lower-rung values (detection, target choice, kill probabilities)
that the pool still holds wide.

**False rejection of the truth.** Same settings as the rung 1–2 table, K = 100, no discrepancy:

| rung | screen | outputs | reference | mean I² | max I > 3 (old) | Bonferroni (default) | k-th largest |
|---|---|---|---|---|---|---|---|
| 3 | min count 10 (default) | 191 | fresh each check | 0.95 | 31/100 | **4/100** | 9/100 |
| 4 | min count 10 (default) | 374 | one draw | 1.21 | 64/100 | **19/100** | 27/100 |
| 4 | min count 10 (default) | 373 | fresh each check, K = 50 | 0.99 | 14/50 | **3/50** | 1/50 |

Committed as `runs/truth_check_rung3_fresh.json` and `runs/truth_check_rung4.json`, `runs/truth_check_rung4_fresh.json`, with logs
(commit `f0afb96`; for example `calibrate_ladder.py --rungs 3 --resume-from runs/ladder_rung12/state.json --truth-check 100 --truth-disc none --truth-only --truth-fresh-ref --jobs 4`).

- **Rung 3: the rule holds.** 4/100 with a fresh reference each check, mean I² 0.95.
- **Rung 4: the rule holds on average, not against this one reference draw.** With a fresh
  reference each check the truth is ruled out 3 times in 50 (6%; 95% Wilson interval 2–16%) and
  mean I² is 0.99, so the variances are right. Against the single reference draw that the climb
  used, it is ruled out 19 times in 100 and mean I² is 1.21: the exceedances pile up on minutes
  (63), P(win) (47) and Blue loss fraction (38), most likely the outputs where that draw sits far
  from its own expected value. Every check is scored against the same draw, so an unlucky draw
  counts against all of them at once. Bonferroni controls the rate averaged over reference draws
  (what alpha means); it does not control the rate given one draw, and with 374 outputs some
  outputs of any one draw will be off. Anyone with one real data set is in the second position.
  Two ways to narrow the gap: a larger reference sample (it shrinks the draw's own error relative
  to the simulator's), or a discrepancy term that absorbs the reference's error on the outputs
  that matter. The climb itself used the default discrepancy term, under which no truth was lost.
- **Rung 4 fresh run is K = 50**, not 100, to keep it under an hour; its interval is wide.

---

## 9. Sensitivity analysis: DOE, metamodel, Sobol

Estimators and the GP formulation are in Appendix A.16–A.17.

`sim/doe.py`, driven by `scripts/doe_sobol.py`.

1. `design(specs, m)`: a maximin-optimized Latin hypercube (`scipy.stats.qmc`) over a rung's free
   parameters. A nearly orthogonal Latin hypercube (Cioppa & Lucas 2007) can replace it by
   loading the SEED Center tables into the same unit-cube interface.
2. `run_design`: simulate every point; returns metric means and Monte Carlo variances.
3. `fit_metamodel(U, y, v)`: an anisotropic-RBF Gaussian process with a white-noise term whose
   floor is the mean Monte Carlo variance (stochastic-kriging style), so the GP does not fit
   noise. `Metamodel.noise_share` is MC variance / total output variance at the design points.
4. `loo_r2`: leave-one-out R². **Trust rule:** `doe_sobol.py` prints
   `(metamodel too noisy: indices are indicative only)` next to any output whose LOO R² is
   below 0.7, so an untrustworthy index cannot be quoted without its warning. Below that
   threshold, raise `--reps` (less noise) or `--design` (more points).
5. `sobol_indices(model, d, N)`: first-order and total-effect indices by the Saltelli scheme
   with Jansen's estimators (Saltelli et al. 2010) on scrambled Sobol samples, with bootstrap
   standard errors.

Demo (rung 1, 24 points × 300 replications, `--out runs/sobol_rung1.json`, committed): LOO R²
0.75–0.86, noise share 0.04–0.05; `pk_at_tank` dominates every output (total index 0.61–0.79),
`theta0_at` next (0.14–0.28), the tank's own parameters matter little. The per-output table is
in the README. At rung 2 with 200 replications the noise share was ~0.7 and LOO R² near zero
(**not committed**; regenerate with `python scripts/doe_sobol.py --rung 2 --reps 200`): the tool
correctly refused to trust those indices.

---

## 10. Discretization: tick and cell convergence

`scripts/convergence.py` reruns one COA pair (SBF, recon + fires, Late Red, offline demo ground,
seed 7) at four tick lengths and two cell sizes, and writes the table plus a run manifest.

Regenerated on 2026-11-29, after the synthetic-ground and line-of-sight fixes (sections 3.3,
3.4), with `python scripts/convergence.py --reps 1500`; committed as `runs/convergence.json` and
`runs/convergence_manifest.json`.

| cell (m) | tick (s) | n | P(win) [95%] | Blue losses [95%] | minutes |
|---|---|---|---|---|---|
| 25.0 | 30.00 | 1500 | 0.339 [0.316, 0.364] | 4.83 [4.74, 4.91] | 5.4 |
| 25.0 | 15.00 | 1500 | 0.587 [0.562, 0.611] | 3.72 [3.63, 3.82] | 4.9 |
| 25.0 | 7.50 | 1500 | 0.716 [0.693, 0.738] | 3.00 [2.90, 3.10] | 4.5 |
| 25.0 | 3.75 | 1500 | 0.714 [0.691, 0.736] | 2.97 [2.87, 3.07] | 4.3 |
| 12.5 | 30.00 | 1500 | 0.317 [0.294, 0.341] | 4.93 [4.84, 5.02] | 5.6 |
| 12.5 | 15.00 | 1500 | 0.569 [0.544, 0.594] | 3.71 [3.61, 3.82] | 5.0 |
| 12.5 | 7.50 | 1500 | 0.663 [0.638, 0.686] | 3.05 [2.94, 3.16] | 4.6 |
| 12.5 | 3.75 | 1500 | 0.718 [0.695, 0.740] | 2.71 [2.60, 2.82] | 4.4 |

**Tick.** At 25 m cells the 15 s tick is not converged: P(win) moves 0.13 from 15 s to 7.5 s,
while 7.5 s and 3.75 s agree within their intervals (0.716 vs 0.714). The mechanism is
simultaneity: within a tick every live unit fires, including units that die that tick, so longer
ticks let more of Red's first volley land before Blue's kills take effect. `TICK_DEFAULT = 7.5`
as a result; `TICK_S = 15` stays the reference tick for parameter statements, and the app exposes
the tick so the check can be repeated on any ground. Report results at 7.5 s; treat 15 s runs as
fast previews. At 12.5 m cells 7.5 s has not settled (0.663 → 0.718 at 3.75 s, intervals not
overlapping): a finer grid needs a finer tick.

**Cell size.** At 3.75 s the 25 m and 12.5 m grids agree on P(win) (0.714 vs 0.718); Blue losses
differ by 0.26 of a vehicle. At 7.5 s the 0.053 gap is the 12.5 m grid's unconverged tick.

> **Correction (2026-11-29).** This section previously reported the 12.5 m rows as
> 0.259 / 0.459 / 0.611 / 0.649 and called cell size the largest numerical artifact in the
> model. Most of that gap came from `synthetic_terrain` building different ground at 12.5 m
> (section 3.3). The two earlier corrections to these rows (2026-09-18, and the AVX-512
> tie-breaking update) are superseded and remain in the git history.

### 10.1 Cell size and the COA ranking

`scripts/cell_size.py` runs the paired SBF-vs-Maneuver comparison (recon and fires on, Late Red,
tick 7.5 s, 2000 replications per COA per cell, common random numbers) on the demo ground
(terrain seed 4) and terrain seeds 11–15, at 25, 12.5, 6.25 and 3.125 m. Four placement modes:

- `--plans 0`: the deterministic best-scored plan, remade on each grid
  (`runs/cell_size_det.json`).
- `--plans 0 --pin`: the 25 m plan's world positions for Red, SBF and OP, snapped to the nearest
  cell of each finer grid; routes are still computed on each grid (`runs/cell_size_pinned.json`).
- `--plans 8 --sample blue --temperature 0.05`: Red's deterministic plan; SBF and OP cells drawn
  with Gumbel noise of scale 0.05 on scores that run from about 0 to 1.2, so picks stay among
  near-best cells (`runs/cell_size_blue.json`).
- `--plans 8 --temperature 0.5`: Red, SBF and OP all drawn with scale-0.5 noise, close to
  uniform over the candidate cells (`runs/cell_size_wide.json`; run before the `--sample` and
  `--temperature` options existed, so its args omit them).

SBF − Maneuver, P(win), each about ±0.02:

| terrain | mode | 25 m | 12.5 m | 6.25 m | 3.125 m |
|---|---|---|---|---|---|
| 4 (demo) | re-planned | +0.051 | +0.006 | +0.083 | −0.028 |
| 4 (demo) | pinned | +0.051 | +0.061 | +0.080 | +0.074 |
| 4 (demo) | Blue near-best | −0.061 | +0.029 | +0.051 | −0.025 |
| 4 (demo) | wide | −0.233 | −0.245 | −0.182 | −0.220 |
| 11 | re-planned / pinned | +0.011 / +0.011 | −0.149 / −0.006 | −0.192 / −0.052 | −0.205 / −0.037 |
| 12 | re-planned / pinned | +0.076 / +0.076 | −0.016 / −0.015 | −0.002 / −0.076 | −0.018 / −0.021 |
| 13 | re-planned / pinned | −0.085 / −0.085 | −0.040 / −0.001 | −0.070 / −0.133 | −0.155 / −0.087 |
| 14 | re-planned / pinned | +0.011 / +0.011 | +0.011 / +0.013 | −0.387 / +0.046 | −0.319 / +0.042 |
| 15 | re-planned / pinned | −0.208 / −0.208 | −0.083 / −0.181 | −0.351 / −0.174 | −0.147 / −0.086 |

Findings:

- **Re-planned, the sign flips across cell sizes on four of six terrains** (4, 11, 12, 14).
- **Pinned, it does not**, except on terrain 12, where Blue almost never wins (P(win) 0.06–0.22).
  On the demo ground SBF stays ahead by 0.05–0.08 at every cell size. The flips come from the
  planner choosing different cells on different grids, not from grid-sampled line of sight, so
  an exact vector LOS method is not indicated.
- **SBF's edge on the demo ground depends on its exact cells.** Among near-best SBF and OP cells
  SBF falls from 0.701 to 0.601 at 25 m and Maneuver leads; sampling Red widely too gives
  Maneuver a lead of 0.14–0.29 on every informative terrain at every cell size, against weaker
  defenses (Maneuver P(win) 0.91–0.99).
- **Levels are not converged.** Pinned, SBF's P(win) on the demo ground is 0.701, 0.899, 0.911,
  0.915 from 25 m to 3.125 m; on terrain 15 it is still moving at 3.125 m (0.545 → 0.840). Part of
  the jump from 25 m is that a defender placed on the 25 m grid can lose building cover when
  snapped to a finer grid, whose building footprints are smaller.

Consequence: a paired comparison is a statement about the plan it was run with. To compare COAs
in general, the plan distribution must be defined in world coordinates (so it does not move with
the grid) and the comparison reported over it (section 16).

---

## 11. Reproducibility: seeds, substreams, manifests

- **Seed.** `simulate(..., seed=[a, b, ...])` feeds a `numpy.random.SeedSequence`. Same seed,
  same tables, same tick → identical results (`test_engine_deterministic_and_bounded`).
- **Named substreams.** The engine draws every random number from one of the streams in
  `engine.STREAMS` (`det_b`, `det_r`, `choice_b`, ..., `breakpoints`), each an independent child
  of the seed. Because every draw has a fixed shape set by the roster, two COAs on the same
  roster consume the same numbers for the same purposes tick by tick: that is what makes the
  paired comparison valid, and it survives switching a mechanic on or off
  (`test_substreams_keep_crn_when_a_mechanic_is_switched`). Rule for engine changes: new draws
  get a **new stream name appended at the end** of `STREAMS`; never reorder it.
- **Manifests.** `manifest.make_manifest(P, seed, terrain, roster, cfg, extra)` records the
  UTC time, code version (git commit and dirty flag, or a hash of `sim/*.py` outside a repo), a
  hash of the parameter dict, the roster, the terrain's source, centre, extent, cell, fetch time
  and a hash of its surface, library versions, the scenario config, and anything passed in
  `extra` (the app passes both COAs, the Red COA, replications, plans, and tick). The app shows
  the manifest under an expander on the Results tab; `calibrate_ladder.py` writes one per run.
  OSM changes over time, so a result is only reproducible with the cached terrain (`cache/`),
  which the manifest identifies. Manifests also carry `terrain_hash`, a SHA-256 over the grid,
  elevation, surface and land cover (`terrain.terrain_hash`).
- **Frozen demo ground.** Generating the synthetic demo ground is not bit-identical across
  machines (np.exp rounds the last digit differently with and without AVX-512, and on Windows), so
  `demo_terrain()` loads the committed `data/demo_terrain_25m.npz` or `data/demo_terrain_12p5m.npz`
  at its default size and seed, and checks the file against the hash in `terrain.DEMO_FROZEN`.
  Other sizes, or `frozen=False`, generate afresh. `python scripts/freeze_demo_terrain.py`
  regenerates the files and prints new hashes; `test_frozen_demo_terrain_hash` fails until the hash
  pinned in the test is updated too.
- **Placement ties.** Many candidate SBF/OP cells tie on score. `scenario._greedy` rounds scores to
  1e-9 and sorts stably, so ties break by candidate order (fixed by the scenario seed) rather than
  by whatever order the CPU's sort routine produces. Without this, the headline differed by 0.016
  between CPUs with and without AVX-512.

---

## 12. Scripts

All scripts add the repository root to `sys.path`, so run them from anywhere.

| Script | Purpose | Main options | Output |
|---|---|---|---|
| `scripts/headline.py` | the README's worked result: one paired COA comparison with CRN | `--reps 2000 --seed 1 --tick 7.5 --out runs/headline.json` | printed table + JSON + manifest |
| `scripts/convergence.py` | tick/cell sweep (section 10) | `--reps 2000 --seed 7 --out runs/convergence.json` | printed table + JSON + manifest |
| `scripts/cell_size.py` | paired SBF vs Maneuver at several cell sizes on several terrains (10.1) | `--terrains 4 11 12 13 14 15 --cells 25 12.5 6.25 3.125 --reps 2000 --plans 0\|8 --sample both\|blue --temperature 0.5 --pin --jobs 4 --out runs/cell_size.json` | printed table + JSON + manifest |
| `scripts/brigade_table.py` | the six-pairing brigade table with an interval on every rate (19.4) | `--reps 100 --seed 0 --terrain-seed 1 --out runs/brigade_table.json` | printed table + JSON |
| `scripts/calibrate_ladder.py` | sample terrains, climb rungs, diagnostics | `--rungs 1 2 [3 4] --terrains 6 --keep 5 --reps 300 --design 40 --waves 2 --half 1500 --reference data.csv --seed 0 --rule bonferroni\|kth\|max3 --alpha 0.05 --disc-frac 0.05 --disc-abs 0.02 --truth-check K --truth-disc both\|default\|none --truth-fresh-ref --truth-first 0 --truth-only --min-count 10 --resume-from runs/ladder_rung12/state.json --jobs 4 --out runs/<ts>` | `state.json` (with the pool), `recovery.json`, `stability.json`, `coverage.json`, `error_trend.json`, `truth_check.json`, `manifest.json`, `log.txt`; `stopped.json` and exit status 2 if a wave rules out everything |
| `scripts/rung_sensitivity.py` | swing each free parameter of a rung across its prior, everything else at the synthetic truth, and report how far each outcome moves in standard errors (8.7) | `--rung 3 --reps 600 --terrain 0 --seed 1 --out runs/ladder_rung34/sensitivity_rung3.json` | printed table + JSON + manifest |
| `scripts/doe_sobol.py` | design, GP, Sobol for one rung | `--rung 1 --design 60 --reps 600 --out runs/sobol.json` | printed indices + JSON |
| `scripts/compare_coas.py` | KN selection over the 8 Blue COAs | `--delta 0.03 --alpha 0.05 --n0 100 --plans 3 --red Late --max-n 6000` | printed table |
| `scripts/adaptive_compare.py` | adaptive plans on and off, Blue-only, Red-only, each drill alone and removed, sensitivity, action–reaction chains, and the COA ranking (20) | `--n 2000 --out runs/adaptive.json [--quick]` | printed table + JSON + manifest |
| `scripts/proficiency_equivalence.py` | how many platforms a given proficiency is worth, case by case, with the power in *s\** = *e*^*p* (19.10) | `--cases RU:defend RU:attack CN:defend --reps 48 --out runs/proficiency_equivalence.json` | printed table + JSON |

The brigade and entity scripts are also listed in 19.x. Run times measured on a laptop
(Python 3.13, `requirements-lock.txt`): `convergence.py --reps 1500` about 2 min;
`headline.py --reps 2000` under 1 min; `doe_sobol --rung 1 --design 24 --reps 300` about 1 min;
`brigade_table.py --reps 100` about 25 min (the brigade engine runs 1.5–3 s per replication);
the ladder demo in section 8.7 about 12 min, and a `cell_size.py` sweep of 6 terrains × 4 cells ×
2000 replications 15–25 min with `--jobs 3` or 4 (both 2026-11-29 on a four-core cloud Linux
machine shared with other runs); `compare_coas` with defaults a few minutes.
Rungs 3–4 and larger designs scale linearly in replications × points × terrains × vignettes:
the rung 3–4 climb in 8.7 took about 50 minutes with `--jobs 4`, and a 100-check rung 3 truth
check with fresh references about 35 minutes (2026-12-01, four-core cloud Linux machine shared
with other runs). Rung 5's entity fit stops after one wave in about 8 minutes with `--jobs 2`.

**Committed artifacts.** `runs/headline.json`, `runs/convergence.json`,
`runs/sobol_rung1.json`, `runs/brigade_table.json`, `runs/ladder_rung12/`, `runs/ladder_rung34/`,
`runs/rung5/`, `runs/adaptive.json`, `runs/proficiency_equivalence.json` and the matching manifests are committed, and the README and this document cite them. Every other quoted number is marked
**not committed** with the command that regenerates it.

---

## 13. The app

`streamlit run app.py`. The sidebar drives everything; the four tabs read the last run.

### Sidebar

| Section | Control | Effect |
|---|---|---|
| Ground | Offline demo / Real ground | choose synthetic valley or OSM + DEM fetch |
| | place name, area half-width, cell size, Load ground | fetch and rasterize |
| Blue COA A / B | armor (SBF, Maneuver, Unsupported), recon, fires | the two COAs compared, paired by CRN |
| Scenario | bearing, start distance, SBF ring, OP ring, dismount distance, Red radius, danger close, time limit | `ScenarioConfig` |
| Red COA | Early / Late, trigger range | Red's fire discipline |
| | Adaptive plans | off (default) = the calibrated engine; on = both sides react to the fight with the drills in section 20 (`DOCTRINE`) |
| Run | replications per COA | 200–5000 |
| | Red plans sampled | 1 = best-scored defense; 2–5 = outer loop over sampled defenses (7.9) |
| | Time step (s) | 3.75 / 7.5 / 15; 7.5 is the converged default (10) |
| | replays kept, seed, Run both COAs | |

### Tabs

- **Ground**: the map with terrain classes, Red positions (AT and infantry, in buildings or
  cover), Blue start line, routes for the current armor choice, SBF positions and OPs, and the
  scenario notes (OSM way counts, fetch time, warnings such as a start line outside the area).
- **Results**: P(win), losses, exchange ratio, decision time for each COA with 95% intervals and
  the paired difference; the CRN diagnostic sentence; "How the fights end" (Aalen–Johansen
  cumulative incidence of Blue-broke vs Red-broke, censoring at the time limit); strength over
  time with pointwise or simultaneous bands (toggle); the run manifest (expander).
- **Where losses happen**: per COA, a heatmap of where Blue units were destroyed with
  empirical-Bayes-shrunk per-cell rates, Red positions sized by how often each was destroyed;
  a quick-pick of which COA or the split view; note when deaths were pooled over several Red plans.
- **Playback**: side-by-side replay of a chosen replication in each COA on the same random
  numbers, with a time slider, play button, unit states (alive, suppressed, mounted, moving,
  seen by the enemy), the event feed for that replication (shooter, target, hit, kill, the
  model's probability of that target choice and of the hit), and a status line.

`tests/test_app.py` drives the app headlessly through a load, a run, the sliders and toggles,
and a multi-plan run.

---

## 14. Tests

`python -m pytest -q` collects **97 tests**: **97 passed in 4 min 18 s** on 2026-12-01 (Linux,
Python 3.13, `requirements-lock.txt`). The headless Streamlit app tests dominate the wall-clock
time. Not yet rerun on Windows.

`pytest.ini` sets `pythonpath = .`.

| File | What it checks |
|---|---|
| `tests/test_sim.py` | the same synthetic ground at every cell size, LOS samples every half cell and keeps a fixed standoff on fine grids, LOS blocking, hit probability vs brute force, Gumbel-max vs logit probabilities, OSM rasterization on synthetic Overpass JSON, terrain save/load, synthetic descriptor targets, scenario tables, every rung roster builds and runs, stochastic vs deterministic placement, engine determinism and bounds, substream CRN under a mechanic switch, tick rescaling, result concatenation, harmless Red never kills, duel monotone in Red lethality (a regression vignette) |
| `tests/test_stats.py` | Wilson coverage, Kaplan–Meier and Aalen–Johansen against exponential truths, KN selects the best of four Gaussian systems, shrinkage behaviour, sup-t wider than pointwise, sequential stopping, CRN diagnostic, ratio interval coverage |
| `tests/test_calibration.py` | descriptors track terrain, design and train/holdout split, terrain library caching, ParamSpec round trip and apply, vignette metrics, history matching keeps a synthetic truth and shrinks, GP + Sobol recover a known additive function, the cutoff rules' false-rejection rates (old rule ≈18% at 72 outputs, new rules ≤5%, Bonferroni also with duplicated outputs), an impossible reference stops the climb and names the output, the lower-rung pool is carried up rather than a point, vignettes accept sequence seeds, the truth check can draw a fresh reference each time, the minimum-count screen drops hit rates with too few hits or misses and only those, scoring points in parallel gives the same numbers as in series, the ladder resumes from a saved state and carries its pool up, rung 5's implausibility and pool summary, and rung 5 stops and names the case it misses when no pair fits |
| `tests/test_adapt.py` | adaptation off reproduces the planned fight bit for bit (all four COA pairs), alternate routes share the planned prefix, asking for alternates does not move the plan, first-tick draws match (CRN), every drill fires somewhere, Red reorients only after a Blue flank, a displacing team does not fire and ends on its alternate, break contact is a Blue failure that lowers Blue losses, no SBF shift without an SBF, config helpers, result concatenation, every rung roster runs adaptive |
| `tests/test_app.py` | headless app: load, run, sliders, segmented controls, simultaneous-band toggle, play; multi-plan run; adaptive run with results and playback |
| `tests/test_brigade.py` | PK derivation ordering, nation catalogs run in the entity engine, force structure with all functional battalions and scaling, brigade engine determinism and force-ratio monotonicity, obstacles depend on engineers, aviation losses bounded, correction loads, coarse OSM rasterizer, every COA and nation pair runs, terrain wrapping, zero-sum LP and bootstrap |
| `tests/test_app_brigade.py` | headless brigade app: run a pairing, move the playback slider, solve the game |
| (in `test_brigade.py`) | proficiency 1 reproduces the fight bit for bit, a less proficient defender decides more slowly and loses more, values outside (0, 1] are refused, and the arithmetic of the equivalence script (monotone baseline, inverse lookup, power fit) |
| (in `test_brigade.py`) | ideal C2 is the zero-latency limit, doctrine runs and logs decision events, Iran carries two lineages and every brigade an HQ, a slowed profile lengthens observed-to-order latency |

Regression policy: when a mechanic changes, `test_duel_monotone_in_red_lethality` and the
rung-roster test guard small-scale behaviour, and the ladder should be rerun on the cached
terrain library to check that fixed parameters do not drift (section 15).

---

## 15. Known limits and findings

**Modelling**

- Parameters are notional. Nothing here is validated against real engagements.
- Red does not counterattack or call fires. With adaptive plans off (the default) its only
  decisions are position (scored, optionally sampled) and fire discipline (Early/Late); with
  them on it can also displace and reorient (section 20).
- The **entity** engine has no obstacles, breaching, smoke, drones, C2 delays, damage states
  or resupply. The **brigade** engine (section 19) does model obstacle belts, breaching and
  C2 latency; it still has no smoke, drones, damage states, EW, fixed-wing air or
  air-defence units. Brigade-specific limits are in 19.6.
- OSM multipolygon relations are ignored; complex woods and courtyards rasterize incompletely.
- Every unit is checked against every enemy each tick (O(NB × NR)); fine to a company team,
  not to a battalion. Range-gated engagement lists are needed above that.
- The lane-model notebook found that parameter uncertainty accounted for about 96% of outcome
  variance versus Monte Carlo error (MC interval ±0.02 on P(win), parameter draws spanning
  0.33–0.72). Expect the same here until the ladder has real reference data.

**Statistics and calibration**

- Intervals cover simulation error (and, in coverage reports, NROY parameter uncertainty).
  They do not cover model error.
- The 15 s tick is not converged (section 10). The default is 7.5 s.
- **COA rankings depend on the plan, and the plan on the grid** (section 10.1). Re-planned on
  each grid, SBF vs Maneuver flips sign across cell sizes on four of six terrains; with the plan
  held fixed it holds on five of six. Levels still move with the cell size, by up to 0.3 in
  P(win) from 25 m to 3.125 m.
- The NROY cutoff holds about its 5% false-rejection rate at rung 1 (4/100) and, with the
  minimum-count screen, close to it at rung 2: 5/100 against one reference draw and 22/300 (7%)
  over 300 fresh references, down from 13/100 and 10/100. The screen leaves out the hit rates
  that rest on a handful of hits or misses; the remaining 2 points of excess are not from sparse
  counts (section 8.7).
  At rung 3 it holds (4/100, fresh references); at rung 4 it holds over fresh references (3/50)
  but not against the one reference draw the climb used (19/100), because the rule controls the
  rate averaged over reference draws, not the rate given one draw (8.7).
- Rung 2's choice-model parameters (`lam_blue`, `lam_red`, `b_threat`) are not identifiable
  from aggregate outcomes. Identifying them needs choice-level data (who shot whom, when, with
  what alternatives available), fitted by conditional-logit maximum likelihood; that is the
  "structured elicitation" route in the plan, not the outcome-matching route.
- Rungs 3 and 4 identify only the breakpoint means, and those only partly (0.62 and 0.69 of the
  prior after the climb). Suppression (`kappa_supp`, `supp_scale`, `fires_supp`), the
  fire-mission rate with recon and the firing detection bonus keep 0.89–0.99 of their priors: a
  full-prior swing of any of them moves no outcome by more than 3.5 standard errors at 600
  replications (8.7). Pinning them down needs vignettes where suppression and fires decide the
  fight, or many more replications.
- Rung 1 identifies `theta0_at` weakly because ATGM shots in the duel vignette cluster in one
  range band where P_H is near 1 for most of the prior; a longer-range duel vignette would help.
- The error-trend diagnostic needs at least two held-out terrains; the demo used one.
- `select_terrains` with few candidates can leave a cluster empty; the demo with five candidates
  kept four. Use 12+ candidates for real work.
- History matching's NROY box is axis-aligned; correlated parameter constraints (e.g. θ × P_K
  trade-offs) are not captured by the box, only by the sample inside it. `nroy_samples` should
  be replaced by resampling the actual NROY points when the box is far larger than they occupy.

**Parameter drift as a signal.** If a parameter fixed at a lower rung wants to move when a
mechanic is added or the rung above is calibrated, it was compensating for something missing
(λ absorbing C2 effects, breakpoints absorbing suppression). Treat drift as evidence of a
missing mechanic, not as something to re-tune away. The cached terrain library and the run
manifests exist so that the same vignettes can be rerun after every engine change.

---

## 16. Roadmap

In the order the plan set: rigor first, then complexity.

**Rigor, remaining**
- Choice-level data path: log (shooter, chosen target, alternatives, utilities) per shot for
  every replication (not only the replay subset) and add a conditional-logit fitter for λ and
  the utility weights.
- The LP game solution and game-value bootstrap live in `sim/stats.py` and drive the brigade
  COA game (7.10, 19.5); wiring them to the company-team app with the Red-plan outer loop as
  Red's strategy set is still open.
- Plan distributions in world coordinates for COA comparisons (where tanks may fire from, how
  Red may defend), so the comparison is over plans and does not move with the grid (10.1). An
  exact vector LOS method is not indicated by the cell-size study.
- Find the last ~2 points of rung-2 false rejection (22/300 against 5%): measure each output's
  empirical-to-estimated variance ratio at the truth and inflate the variances that run low,
  or bootstrap the implausibility denominator (8.7).
- Ratio outputs dropped by the minimum-count screen carry information the match no longer uses.
  Pooling range bands, or modelling hits as binomial counts in the implausibility instead of a
  normal ratio, would keep it (8.4, 8.7).
- Vignettes that isolate suppression and indirect fires (for example a pinned-down section under
  a fire mission with no maneuver), so rungs 3–4 can identify their suppression and fires
  parameters (8.7).
- A terrain-dependent term in the aggregate engine's exposure and detection, so rung 5 can match
  the entity engine case by case and not only on average (19.7).
- Replace box refocusing in history matching with emulator-based implausibility (GP per output)
  so later waves need fewer simulator runs.
- Real-ground terrain library: candidate pool from a list of training-area coordinates,
  descriptors from OSM ground, holdout by descriptor distance.

**Complexity, deferred until rungs 1–3 are stable**
- Obstacles and breaching (minefields, wire, ditches) with breach time and breach-under-fire.
- Smoke (obscuration as a time-varying visible-fraction multiplier).
- Drones as recon (detection from above, ignoring most LOS) and as strike.
- Red agency: displacement to alternate positions, local counterattack, Red fires.
- C2: order delays and decision latency, so the net's effect is not instantaneous.
- Damage states (mobility kill, firepower kill) instead of binary alive/dead.
- Multipolygon OSM relations; seasonal foliage; ditches and embankments from finer DEMs.
- Battalion scale: range-gated engagement lists, echeloned units.

---

## 17. References

- Craig, P. S., Goldstein, M., Seheult, A. H., & Smith, J. A. (1997). Pressure matching for
  hydrocarbon reservoirs: a case study in the use of Bayes linear strategies for large computer
  experiments. *Case Studies in Bayesian Statistics*, 3, 37–93. (history matching)
- Vernon, I., Goldstein, M., & Bower, R. G. (2010). Galaxy formation: a Bayesian uncertainty
  analysis. *Bayesian Analysis*, 5(4), 619–669. (history matching with emulators)
- Kim, S.-H., & Nelson, B. L. (2001). A fully sequential procedure for indifference-zone
  selection in simulation. *ACM TOMACS*, 11(3), 251–273. (KN)
- Saltelli, A., Annoni, P., Azzini, I., Campolongo, F., Ratto, M., & Tarantola, S. (2010).
  Variance based sensitivity analysis of model output. *Computer Physics Communications*,
  181(2), 259–270. (Sobol estimators)
- Cioppa, T. M., & Lucas, T. W. (2007). Efficient nearly orthogonal and space-filling Latin
  hypercubes. *Technometrics*, 49(1), 45–55. (NOLH designs)
- Ankenman, B., Nelson, B. L., & Staum, J. (2010). Stochastic kriging for simulation
  metamodeling. *Operations Research*, 58(2), 371–382.
- Law, A. M. (2015). *Simulation Modeling and Analysis*, 5th ed. McGraw-Hill. (sequential
  interval estimation, CRN)
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference.
  *JASA*, 22(158), 209–212.
- Aalen, O. O., & Johansen, S. (1978). An empirical transition matrix for non-homogeneous
  Markov chains based on censored observations. *Scandinavian Journal of Statistics*, 5, 141–150.
- DerSimonian, R., & Laird, N. (1986). Meta-analysis in clinical trials. *Controlled Clinical
  Trials*, 7(3), 177–188. (moment estimator used for shrinkage)
- McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior. In
  *Frontiers in Econometrics*. (random-utility target selection)

---

## 18. Data attribution and licences

- Map data © OpenStreetMap contributors, available under the Open Database Licence (ODbL).
  Fetched through the Overpass API; respect its usage policy (the app identifies itself and
  caches results).
- Elevation: AWS Terrain Tiles (Terrarium), derived from open elevation sources including SRTM,
  ETOPO1, and national datasets; see the Terrain Tiles attribution page.
- Geocoding: Nominatim (OSM Foundation usage policy applies).
- Basemap: © CARTO, © OpenStreetMap contributors.

The code in this repository is provided for educational and analytical use. The model is a
teaching and methodology instrument; do not use its outputs for operational decisions.

---

## 19. Brigade against brigade

### 19.1 Why a second engine

A brigade fight is roughly 100 companies a side, 30 km of ground, and 8 hours. The entity engine
is O(units²) per tick with a ray-cast LOS table per route cell; it would take hours per
replication at that size and the per-vehicle detail would be fiction anyway (the parameters are
notional). The standard answer is a hierarchy of models: an aggregate engine whose company-level
kill rates are derived from the entity engine, plus a check that the two agree where they
overlap. That is what `sim/brigade.py` and `scripts/aggregation_check.py` do.

### 19.2 Nation catalogs and brigade structure (`sim/nations.py`)

Five nations, each filling the same ten classes: `tank`, `ifv`, `inf` (dismount platoon),
`atgm` (AT team), `recon`, `howitzer` (tube battery), `rocket` (MLRS battery), `engineer`
(breach/obstacle vehicles), `support` (sustainment trucks), `attack_helo`. Every class has the
entity engine's attribute schema (area, θ0, θs, θt, sensor, signature, fire rate, suppression
terms, value, speed) plus a **protection tier** (0 dismount … 4 modern MBT), a **warhead tier**
(0 small arms … 4 tank gun), an optional secondary weapon (an IFV's ATGM), range, ammo,
platforms per company, and for artillery a notional kills-per-round lethality and rate of fire.
Nation-level: `quality` (multiplies P_K and fire rate), `c2_delay_min` (fire-mission latency),
`recon_uas` (detection multiplier), `shorad` (organic short-range air-defence density, 0–1).

Every brigade has the same functional elements, filled from the nation's template with its own
weights (a Russian brigade is fires-heavy, a Chinese one has four maneuver battalions, an Iranian
one is tank-heavy and thin on enablers, a North Korean one is infantry in light carriers with the
most artillery per maneuver battalion and the oldest equipment):

| Element | US (ABCT-like) | Russia (MR brigade / BTGs) | China (heavy CA brigade) | Iran (armoured brigade) | North Korea (mechanized brigade) |
|---|---|---|---|---|---|
| maneuver battalions | 3 CABs × (2 tank + 2 mech cos) | 3 MR bns × (1 tank + 3 MR cos) as BTGs + 1 tank bn (3 cos) | 4 CA bns × (2 tank + 2 mech cos) | 2 tank bns (3 cos) + 1 mech bn (3 cos) | 4 mech bns × 3 cos in light carriers + 1 tank bn (3 cos) |
| anti-tank battalion | — | 3 Kornet companies | — | 1 Toophan company | 2 Bulsae-2 companies |
| cavalry / reconnaissance | squadron: 3 troops (scouts + 4 Bradleys) | recon bn: 2 troops (+ UAV) | recon bn: 3 troops | 2 troops | 1 company, no vehicles |
| fires | 3 × 6 M109A7 | 6 tube + 3 rocket batteries (two howitzer bns + a rocket bn) | 3 tube + 2 rocket batteries | 3 tube + 2 rocket batteries | 6 tube + 3 rocket batteries |
| engineer battalion | 2 cos × 14 breachers | 2 × 10 IMR/UR-77 | 2 × 12 | 2 × 10 | 1 × 8 |
| support battalion | 3 cos × 20 trucks | 3 × 20 | 3 × 20 | 3 × 16 | 2 × 14 |
| attack aviation enabler | 2 × AH-64E, 16 missiles/sortie | 2 × Ka-52, 12 | 2 × Z-10, 12 | 2 × AH-1J, 8 | none |
| SHORAD factor | 0.25 | 0.70 | 0.70 | 0.40 | 0.45 |
| tank θ0 (mrad) / protection / sensor | 0.22 / 4 / 1.00 | 0.32 / 3 / 0.75 | 0.28 / 3 / 0.85 | 0.45 / 3 / 0.55 | 0.55 / 3 / 0.45 |
| quality / readiness / C2 delay (min) | 1.00 / 0.95 / 4 | 0.85 / 0.85 / 8 | 0.90 / 0.90 / 6 | 0.70 / 0.75 / 12 | 0.60 / 0.80 / 15 |
| platforms (maneuver) / companies | 331 (204) / 25 | 315 (186) / 36 | 324 (201) / 31 | 180 (94) / 24 | 251 (168) / 31 |

Templates are lists of battalion compositions (`battalions=[dict(tank=1, ifv=3)] * 3 +
[dict(tank=3, ifv=0)]`), so any structure can be expressed. HIMARS is a division asset and is
left out of the US brigade; add `rocket_batteries=1` to attach one.

The last row counts the brigade command post, a soft high-value company added with the C2
layer (19.9); earlier versions of this table left it out and were one company and four to six
platforms low.

**North Korea (added 2026-12-03).** A fifth nation, code `KP`, built the same way as the other
four and just as notional. The template is a mechanized brigade as open sources describe the
type: infantry carried in light tracked carriers that are not fighting vehicles (protection 1,
no anti-tank missile on the carrier), one tank battalion of 1960s-pattern tanks, and more tube
and rocket artillery per maneuver battalion than any other catalog entry. It has the lowest
quality (0.60), the worst optics, the fewest drones (`recon_uas` 0.9), no attack aviation, and
the slowest fire missions (15 min). Nothing here was fitted to data, and none of it is a
statement about the Korean People's Army.

**U.S. brigade types.** The U.S. catalog has three brigades: the armored one above, a Stryker
brigade and a mobile brigade. The last two are variants of the same nation, reached through
`BRIGADE_TYPES["US"]` or `nation_for("US", "stryker")`. They keep the `US` code, so quality, C2
delay, lineage and decision profile are the armored brigade's, and `NATIONS` has one entry per
nation (five). Only equipment and structure differ. `nation_for("US")` and
`nation_for("US", "armored")` return the same object as `NATIONS["US"]`, so nothing that ignores
brigade types changes.

| Element | US armored (default) | US Stryker | US mobile |
|---|---|---|---|
| maneuver battalions | 3 CABs × (2 tank + 2 mech cos) | 3 infantry bns × 3 rifle cos in Stryker carriers | 3 infantry bns × 3 rifle cos in squad vehicles |
| company vehicle (`ifv` class) | M2 Bradley: protection 2, autocannon + TOW, 14 per co | Stryker ICV: protection 1, 30 mm, no ATGM, 14 per co | Infantry Squad Vehicle: protection 1, machine gun, 11 per co |
| AT teams | 6 per bn | 9 per bn + a 9-team weapons troop | 12 per bn (rifle companies + multi-purpose company) |
| cavalry / reconnaissance | squadron: 3 troops (scouts + 4 Bradleys) | squadron: 3 troops (scouts + 4 Strykers) | 2 troops of scouts, no vehicles (brigade reconnaissance company + battalion scouts) |
| fires | 3 × 6 M109A7 | 3 × 6 towed M777 (2 rounds/min, unprotected) | 3 × 6 towed 105/155 mm (17.5 km, lethality 0.022 vs 0.030) |
| engineer | 2 cos × 14 breachers | 2 cos × 12 squad vehicles | 1 co × 8 |
| support | 3 cos × 20 trucks | 3 × 20 | 3 × 16 |
| detection multiplier (`recon_uas`) | 1.6 | 1.6 | 2.0 |
| platforms (maneuver) / companies | 331 (204) / 25 | 315 (192) / 23 | 244 (153) / 20 |

The structures follow open descriptions: three infantry battalions of three rifle companies in
both; a cavalry squadron with a weapons troop and a towed 155 mm battalion in the Stryker
brigade; in the mobile brigade a multi-purpose company in each battalion, a brigade
reconnaissance company in place of the cavalry squadron, and fires, engineer and support
elements attached from the division. The attribute values are synthetic, as everywhere in this
file. Four simplifications matter:

- Every Stryker carrier is modelled with the 30 mm gun, and the weapons troop is nine more AT
  teams, not TOW vehicles.
- The squad vehicle fills the `ifv` class and stays with its company in the fight. In practice
  it would be left behind the line, so the mobile brigade's vehicle losses are overstated and
  its maneuver loss fraction is not comparable with the armored brigade's.
- The squad vehicle sits at protection tier 1, the lowest vehicle tier. That understates how
  easily small arms stop an unarmored truck. Tier 0 is not an option: it is the dismount column
  of `CLASS_PK`, where tank guns and ATGMs have their lowest P(kill), so it would make the truck
  harder to kill than an armored carrier.
- Loitering munitions, mortars and counter-drone systems are not modelled. More AT teams and
  the higher detection multiplier stand in for them.

P(kill | hit) is **derived**, not typed in: `CLASS_PK[warhead, protection] × quality`, taking the
better of the main and secondary weapon against each target. `entity_params(blue, red)` maps any
nation pair onto the entity engine's six slots so the calibration ladder can run any pairing.

**Every number is synthetic.** They encode open-source qualitative characterizations and
nothing else; the app labels them as such.

### 19.3 The aggregate engine (`sim/brigade.py`)

The mean-field derivation that ties this engine to the entity engine is Appendix A.19; the correction fit is A.20.

- **Ground.** `synthetic_brigade_terrain(half=15000, cell=300, relief, cover, urban, river)`: a
  `BrigadeTerrain` with bare-ground elevation for LOS, continuous cover and urban fractions that
  reduce exposure (`exposure = 1 − 0.6·cover − 0.2·urban`), a river with four bridges, and roads.
  `brigade_terrain_from(terrain)` wraps a fine entity-engine terrain for the aggregation check.
  LOS is cast on the ground with `los_fraction` and cached per cell pair in the terrain object, so
  the cache is shared across replications and COAs.
- **Entities.** `build_force(nation, side, copies, strength)` turns a template into companies:
  a vector of platform counts by class, battalion id, and role (maneuver / recon / battery).
  `copies` gives multi-brigade attacks; `strength` scales counts (a brigade at 70%).
- **Plans.** Attacker schemes: `two_up` (two battalions abreast, reserve committed at 2 h or when
  a lead battalion breaks), `penetration` (column on one axis), `envelopment` (one battalion
  fixes short of the line, two swing north). Defender schemes: `forward` (battalions on line at
  +2 km), `depth` (two forward, the rest on a second line at +5.5 km), `mobile` (two forward, a
  reserve that counterattacks toward the most advanced attacker when a forward battalion falls
  under 60%). Recon screens ahead of both; batteries sit on gun lines. Objective at (6.5 km, 0).
- **Detection.** Side-level network: each enemy company's hazard per minute sums, over own
  companies with LOS, sensing strength × signature × visible fraction × (1000/D)², times the
  nation's UAS factor and a firing bonus, plus a small wide-area trickle; detections persist five
  minutes.
- **Direct fire.** For each (shooter company, class a, target company, class b): P_H from the
  circular-normal kernel on the visible fraction, P_K from the derived matrix, range gating, and an
  **acquisition fraction** `1 − exp(−4·hazard_ab)` from the entity detection hazard so fire is
  acquisition-limited at long range exactly as it is in the entity engine. Shots per minute are
  `4 × fire_rate × quality × count × (1 − 0.7·suppression)`; each company allocates them across
  (target, class) in proportion to expected value (the λ = 1 logit). Expected kills are drawn by
  dithered rounding (`floor(E + U)`, unbiased), never exceeding the platforms present. Dug-in
  defenders get posture exposure 0.6 while stationary.
- **Indirect fire.** A battery with a detected target in range starts a three-minute mission with
  probability `1/c2_delay` per minute, then waits `c2_delay` minutes (displace, re-target).
  Kills per class = rounds × lethality × class vulnerability (`IND_VULN`: dismounts 1.0, IFV
  0.35, tank 0.12) × cover reduction; the target is suppressed. Batteries that fired are easier
  to detect for five minutes, so counter-battery fire emerges from the same rules.
- **Engineers, obstacles, breaching.** The defender's engineer battalion lays obstacle belts
  (minefield + wire) 700 m in front of each occupied line, one 300 m cell per 0.7 engineer
  vehicle, split across the battalion sectors. An attacking company that reaches an unbreached
  obstacle cell halts, takes mine losses (Poisson, 4% of its vehicles), and breaches in 12 minutes
  if an attacker engineer company is alive, unsuppressed and within 1.5 km, else 40 minutes; while
  halted its exposure is ×1.3. A breached cell becomes a lane for everyone behind. Attacker
  engineer companies travel 1.2 km behind the lead battalions.
- **Support battalion and ammunition.** Each side has an indirect-fire stock of 100 rounds per
  tube; missions draw it down; the support battalion refills it at 20 rounds per tube per hour
  scaled by the fraction of support platforms still alive. Support companies sit in the rear as
  soft, high-value targets for artillery and aviation, so interdicting sustainment shows up as a
  fires battalion that goes quiet.
- **Cavalry.** Recon troops carry both scouts (high sensor, low signature) and a few vehicles
  (`cav_ifv_per_troop`), so they screen, fight for information, and can be killed.
- **Attack aviation.** A two-ship team flies 20-minute sorties with a 60-minute turnaround once
  the side has detected an enemy concentration: it takes station 6 km toward its own side from the
  centroid of detected targets, engages detected companies within its missile range (guided
  missile, P_H ≈ 0.4 per shot at standoff, P_K from warhead tier 3 vs the target's protection),
  prefers high-value targets, and suppresses what it hits. Each minute on station each
  helicopter is lost with probability `0.012 × enemy shorad × min(1.5, enemy maneuver companies
  within 8 km / 5)`. Helicopters are not targets for ground direct fire or artillery.
- **Breakpoints.** Company: Beta(8, 8) on fraction of maneuver platforms lost; a battalion with
  half its companies broken is broken. Brigade: attacker culminates when effective maneuver
  strength (unbroken companies) falls below Beta(10, 10); defender breaks below Beta(11, 9).
  Outcome: `cause` 2 (objective seized: three unbroken attacker maneuver companies within 1.5 km
  and no unbroken defender company there, or the defender broke), 1 (attacker culminated), 0
  (censored at 8 h).
- **Kill draws.** Direct-fire, artillery and aviation kills are Poisson-thinned expected counts,
  capped at the platforms present (`kill_draw="poisson"`; `"dither"` restores the lower-variance
  rounding draw). The direct-fire expectation is multiplied by the rung-5 correction (19.7).
- **CRN.** Thirteen named substreams; draw shapes are fixed by the force structure, so all nine
  COA pairs of a nation matchup share random numbers (Poisson draws weaken the pairing slightly
  compared with uniform draws).
- **Output** `BrigadeResult`: win, cause, minutes, losses by class per side, maneuver strength
  per minute per side, initial counts, aviation sorties, rounds left, the obstacle grid, position
  tracks for logged replications.

Runtime: 0.3–2 s per replication on a laptop depending on how long the fight runs.

### 19.4 What it shows

`python scripts/brigade_table.py --reps 20` on synthetic ground (terrain seed 1, run seed 0),
full brigade combat teams, two-up vs forward, corrected kill rates (19.7). Generated at commit
`a475843` and committed as `runs/brigade_table.json`, which also carries losses by class and the
initial count of every class.

**20 replications is a small sample and the intervals say so**; a rate near 0.5 carries a Wilson
interval about 0.40 wide. The table separates 2:1 from 1:1 and nothing finer. Raising `--reps`
to 100 takes roughly 60 minutes of CPU for the six pairings.

| Pairing (two-up vs forward) | n | P(objective seized) [95% Wilson] | attacker maneuver losses [95%] | defender maneuver losses [95%] | minutes [95%] | censored |
|---|---|---|---|---|---|---|
| US x1 -> RU x1 | 20 | 0.000 [0.000, 0.161] | 0.265 [0.240, 0.291] | 0.138 [0.111, 0.166] | 75 [61, 89] | 0.00 |
| US x2 -> RU x1 | 20 | 0.700 [0.481, 0.855] | 0.222 [0.204, 0.240] | 0.325 [0.298, 0.352] | 131 [110, 152] | 0.00 |
| RU x1 -> US x1 | 20 | 0.000 [0.000, 0.161] | 0.285 [0.260, 0.309] | 0.128 [0.110, 0.145] | 159 [132, 185] | 0.00 |
| RU x2 -> US x1 | 20 | 0.800 [0.584, 0.919] | 0.163 [0.143, 0.182] | 0.312 [0.276, 0.348] | 248 [207, 290] | 0.00 |
| CN x1 -> IR x1 | 20 | 0.500 [0.299, 0.701] | 0.170 [0.142, 0.198] | 0.304 [0.265, 0.343] | 106 [79, 133] | 0.00 |
| IR x2 -> CN x1 | 20 | 0.000 [0.000, 0.161] | 0.303 [0.276, 0.331] | 0.100 [0.086, 0.114] | 408 [363, 454] | 0.40 |

**U.S. brigade types against the same Russian brigade.** Pairings 6-13 of the same script
(`python scripts/brigade_table.py --reps 20 --only 6 7 8 9 10 11 12 13`), same ground, seeds and
schemes, generated at commit `cbe5d4c` and merged into `runs/brigade_table.json`. Each row of
that file now carries the `code_version` it was generated at; the six rows above are unchanged
and still say `a475843`. The armored rows to compare with are the first four rows of the table
above.

| Pairing (two-up vs forward) | n | P(objective seized) [95% Wilson] | attacker maneuver losses [95%] | defender maneuver losses [95%] | minutes [95%] | censored |
|---|---|---|---|---|---|---|
| US stryker x1 -> RU x1 | 20 | 0.000 [0.000, 0.161] | 0.317 [0.284, 0.349] | 0.091 [0.070, 0.113] | 168 [140, 197] | 0.00 |
| US stryker x2 -> RU x1 | 20 | 0.250 [0.112, 0.469] | 0.283 [0.263, 0.304] | 0.253 [0.232, 0.273] | 282 [253, 311] | 0.00 |
| RU x1 -> US stryker x1 | 20 | 0.450 [0.258, 0.658] | 0.239 [0.216, 0.261] | 0.284 [0.243, 0.324] | 249 [204, 295] | 0.05 |
| RU x2 -> US stryker x1 | 20 | 1.000 [0.839, 1.000] | 0.108 [0.091, 0.126] | 0.367 [0.331, 0.403] | 210 [171, 249] | 0.00 |
| US mobile x1 -> RU x1 | 20 | 0.000 [0.000, 0.161] | 0.295 [0.267, 0.324] | 0.083 [0.067, 0.100] | 108 [91, 124] | 0.00 |
| US mobile x2 -> RU x1 | 20 | 0.350 [0.181, 0.567] | 0.290 [0.254, 0.326] | 0.249 [0.218, 0.281] | 194 [166, 223] | 0.00 |
| RU x1 -> US mobile x1 | 20 | 0.600 [0.387, 0.781] | 0.226 [0.204, 0.247] | 0.323 [0.286, 0.359] | 279 [241, 318] | 0.00 |
| RU x2 -> US mobile x1 | 20 | 1.000 [0.839, 1.000] | 0.085 [0.071, 0.099] | 0.331 [0.301, 0.361] | 158 [127, 188] | 0.00 |

- *Defending at even odds, the armored brigade holds and the lighter two do not reliably.* The
  Russian brigade seizes the objective in 0 of 20 against the armored brigade
  (0.000 [0.000, 0.161]), in 9 of 20 against the Stryker brigade (0.450 [0.258, 0.658]) and in
  12 of 20 against the mobile brigade (0.600 [0.387, 0.781]). Both gaps from the armored brigade
  are outside their intervals.
- *Attacking at 2:1, armored is ahead of Stryker; armored against mobile is not resolved.*
  0.700 [0.481, 0.855] for armored against 0.250 [0.112, 0.469] for Stryker, intervals that just
  fail to overlap, and 0.350 [0.181, 0.567] for mobile, which overlaps the armored interval.
- *The Stryker and mobile brigades cannot be told apart at n = 20* in either role. Giving the
  squad vehicle the Stryker's presented area, signature and target value does not separate them
  either: 0.400 [0.219, 0.613] at 2:1 in the attack and 0.500 [0.299, 0.701] seized in the
  defence (20 replications, **not committed**; `dataclasses.replace` on
  `US_MOBILE.equipment["ifv"]`). An earlier draft gave the squad vehicle a target value of 0.3,
  below a supply truck's, and the mobile brigade then looked better than the Stryker brigade at
  n = 12; the value was raised to 0.5, the rifle platoon's, for that reason.
- *Maneuver loss fractions are not comparable across brigade types.* The denominator is every
  platform in the maneuver classes, and for the mobile brigade most of those are unarmored
  squad vehicles (19.2).

These rows say what the notional templates do in this engine. They are not statements about
real Stryker or mobile brigades, and nothing in the calibration ladder has touched the new
equipment entries.

**North Korea against the U.S. armored brigade.** Pairings 14-17
(`python scripts/brigade_table.py --reps 20 --only 14 15 16 17`), same ground, seeds and schemes,
generated at commit `0668122` and merged into `runs/brigade_table.json`.

| Pairing (two-up vs forward) | n | P(objective seized) [95% Wilson] | attacker maneuver losses [95%] | defender maneuver losses [95%] | minutes [95%] | censored |
|---|---|---|---|---|---|---|
| US x1 -> KP x1 | 20 | 1.000 [0.839, 1.000] | 0.035 [0.028, 0.041] | 0.397 [0.374, 0.420] | 65 [60, 71] | 0.00 |
| US x2 -> KP x1 | 20 | 1.000 [0.839, 1.000] | 0.015 [0.012, 0.018] | 0.407 [0.383, 0.431] | 56 [51, 61] | 0.00 |
| KP x1 -> US x1 | 20 | 0.000 [0.000, 0.161] | 0.285 [0.268, 0.303] | 0.027 [0.020, 0.033] | 306 [271, 341] | 0.05 |
| KP x2 -> US x1 | 20 | 0.000 [0.000, 0.161] | 0.192 [0.181, 0.202] | 0.067 [0.061, 0.074] | 458 [437, 479] | 0.80 |

- *The armored brigade beats this template at even odds in both roles.* It seizes the objective
  in 20 of 20 attacking one-on-one, in about an hour, losing 3.5% of its maneuver platforms
  against 40% of the defender's. This is the only pairing in the table where an attacker wins at
  1:1; against the Russian brigade the same attack succeeds in 0 of 20.
- *The North Korean attack does not succeed at 1:1 or 2:1, and at 2:1 it mostly does not finish.*
  0 of 20 seized in both rows. At 2:1, 80% of fights are still going at the eight-hour limit, so
  the 0.000 is "no decision inside eight hours" far more often than "attack defeated", and the
  loss fractions in that row are losses up to the cut-off, not final losses.
- *The stall was not removed by changing one parameter.* Substituting the U.S. C2 profile,
  raising quality, attacking with three brigades, and putting an anti-tank missile on the carrier
  each left the attack undecided at the limit. Those were small exploratory runs that were **not
  committed**, so no numbers are quoted from them; rerun before relying on this. The likely cause
  is structural: the carriers cannot kill armor, the tank battalion is one of
  five, and the engine has no way for massed artillery to break a defender on its own (19.6).
  Treat the attacking rows as a limit of the model, not as a finding.

Nothing in the calibration ladder has touched the North Korean catalog.

**What the intervals support.**

- *Force ratio, holding both nations fixed.* Doubling the attacker moves P(seized) from
  0.000 [0.000, 0.161] to 0.700 [0.481, 0.855] for US -> RU, and from 0.000 [0.000, 0.161] to
  0.800 [0.584, 0.919] for RU -> US. Both gaps are far outside their intervals. This is a
  controlled comparison: only the number of attacking brigades changes.
- *Force ratio is not sufficient.* IR x2 -> CN seizes the objective in 0 of 20 at the same 2:1
  ratio, with 40% of fights censored at the eight-hour limit. Quality, enablers and defender
  air defence are doing work that the ratio alone does not capture.
- *Attack aviation attrites heavily where the defender has dense SHORAD.* Iran loses
  2.1 of 4 attack helicopters per fight against China (n = 20, `runs/brigade_table.json`),
  against 0.1 of 2 for the US against Russia.

**Deleted for lack of evidence (2026-09-18).** The previous version of this section claimed
"force ratio dominates at equal quality" - the nations in the table differ in quality, so that
comparison was never run. It also reported that Iran's Cobra pair "does not survive eight hours
against Chinese air defence (1.95 of 2 lost per fight)"; the regenerated run loses 2.1 of 4, or
about half, not nearly all. Two further claims - that Russian obstacle belts cost the US attack
"roughly 15 minutes and 4% of the vehicles that hit them", and that the Russian defender ends
with 470 of 5400 rounds - came from runs that were not kept, and the first needs an
obstacles-on/obstacles-off comparison that this script does not run. All four have been removed
rather than softened. The claim that the scheme game "only discriminates schemes near even odds"
needs `scripts/brigade_game.py`, which was not rerun; regenerate it before restating it.

### 19.5 App (`app_brigade.py`)

Sidebar: attacker and defender nation, brigades per side, strength per side, schemes, synthetic
ground knobs, replications, seed. "Run this pairing" gives P(objective seized) with a Wilson
interval, loss fractions, decision time, losses by class, the Aalen–Johansen incidence of
culmination vs seizure, maneuver strength bands, and a minute-by-minute position map of the
first logged replication. "Solve the 3×3 COA game" runs all nine scheme pairs on shared random
numbers and shows the payoff heatmap, the LP value with its bootstrap interval, and both sides'
minimax mixes. An expander shows the notional catalogs in play.

### 19.6 Limits specific to the brigade level

- The U.S. Stryker and mobile brigades (19.2) are structure-only variants. The ten-class schema
  has no mortar, loitering-munition or counter-drone class, the squad vehicle is carried into the
  fight, and artillery lethality against a class is fixed by class (`IND_VULN`), so an unarmored
  squad vehicle is as hard to hit with artillery as a Bradley.
- The North Korean brigade (19.2) attacks without result in this engine (19.4). The things an
  attack of that kind would rely on are not modeled: long-range artillery and rockets held above
  brigade level, special-operations forces in the rear, chemical fires, infiltration on foot, and
  the restrictive ground of the peninsula (the table uses the same rolling synthetic ground for
  every pairing). The defending rows are less affected.
- Defender battalions are static except the mobile reserve; no withdrawal to depth positions,
  no counter-mobility beyond the initial belts, no EW, no fixed-wing air, no air-defence
  attrition (SHORAD is a factor, not a unit).
- Detection is a side-level network, not per company; the acquisition fraction stands in for
  per-pair detection.
- Breakpoint parameters at company, battalion and brigade level are notional and untested
  against anything; so are the obstacle, breach, ammunition and aviation constants at the top of
  `sim/brigade.py`.
- The rung-5 correction (19.7) was fitted on company fights and is applied to brigade fights;
  that is an extrapolation with no check above company scale.
- The rung-5 correction matches the entity engine only on average: on single terrains its
  defender loss fraction is off by up to ±0.15, and no pair of kill-rate multipliers removes that
  (19.7).

### 19.7 Rung 5: the aggregation correction (`scripts/rung5_calibrate.py`)

The aggregate engine is calibrated against the entity engine the same way the entity engine is
meant to be calibrated against data: run the same company fight in both (one company team vs
one AT platoon, three synthetic terrains, US→RU and CN→IR, so six cases), then history-match the
two multipliers on the aggregate direct-fire kill rates, attacker→defender `kill_scale_att` and
defender→attacker `kill_scale_def`, both on a log scale over 0.2–5. The matched outputs are the
attacker and defender loss fractions on each case (12 outputs); P(win) and duration are reported,
not matched. A pair is ruled out by the Bonferroni rule of section 8.4 (cutoff 3.00 at 12
outputs), with the entity engine's mean over 900 replications as the reference, 300 aggregate
replications per candidate, and the ladder's default discrepancy tolerance (5% of the reference
plus 0.02). Until 2026-12-01 the fit was alternating bisection on the loss fractions averaged
over the six cases.

**Method check on a known answer.** With the aggregate engine itself at hidden multipliers
(0.7, 2.0) as the reference (`runs/rung5/method/`: `recovery.json`, `truth_check.json`, log, manifest):

- Recovery (three waves of 40, no discrepancy term): 2/40, 28/40 and 28/40 pairs not ruled out;
  `kill_scale_att` [0.567, 0.723], `kill_scale_def` [1.669, 2.049]. Both truths inside.
- Truth check: the hidden pair scored 100 times against a fresh reference each time, no
  discrepancy: mean I² 0.93, ruled out 3/100.

**Against the entity engine every pair is ruled out** in the first wave
(`runs/rung5/stopped.json`, `runs/rung5/log.txt`, commit `2eccc26`). The best of 40 pairs,
(0.40, 1.85), reaches a statistic of 3.83 against the cutoff of 3.00; its four worst outputs are
all defender loss fractions. The shipped correction is scored on the same cases with 900
replications and is ruled out too:

| | raw (1, 1) | shipped (0.628, 2.537) | best of wave 1 (0.399, 1.852) |
|---|---|---|---|
| rule statistic (cutoff 3.00) | | 3.67 | 3.83 |
| attacker loss gap, mean over six cases | −0.211 | +0.018 | |
| defender loss gap, mean over six cases | +0.236 | +0.007 | |
| defender loss gap by case: t0 US-RU, t0 CN-IR | | −0.149, −0.154 | −0.166, −0.162 |
| t1 US-RU, t1 CN-IR | | +0.152, +0.160 | +0.108, +0.135 |
| t2 US-RU, t2 CN-IR | | +0.004, +0.027 | −0.025, +0.011 |

Gaps are aggregate minus entity. The pattern is the same in both nation pairings and at every
multiplier pair tried: relative to the entity engine, the aggregate engine kills too few defenders
on terrain t0 and too many on t1. A kill-rate multiplier scales every terrain alike, so it cannot
remove a gap that changes sign with the ground. The old fit matched the six-case averages, which
is why it reported agreement to about 0.01. The likely cause is how the aggregate engine turns the
ground into exposure and detection (cell fractions of cover and urban terrain, side-level
acquisition) against the entity engine's per-pair line of sight; that is a hypothesis, not yet
checked.

`data/aggregation_correction.json` is left unchanged and still loaded by `BrigadeSim`, so the
brigade results in 19.4 do not move. Treat it as an average correction with a terrain-dependent
error of about ±0.15 in defender loss fraction at company scale. On an empty wave the script
writes `stopped.json` (best pair, worst outputs, gaps by case, the shipped pair's gaps), keeps the
correction file and exits with status 2, as the ladder does.

### 19.8 Real ground at brigade scale

`brigade.osm_brigade_terrain(lat, lon, half=15000, cell=300)` fetches AWS Terrain Tiles at zoom
11 and a coarse OSM query (wood/scrub/forest, residential/industrial/commercial landuse, water
and rivers, motorway–tertiary roads), rasterizes on a 100 m temporary grid, and block-averages
into cover, urban, water and road fractions per 300 m cell (`rasterize_coarse`). Residential and
industrial landuse stands in for buildings, which are not fetched at this scale. Roads crossing
water become bridges. The parser is tested offline on synthetic Overpass JSON; the network path
is untested in this sandbox, like the entity-scale fetch.

### 19.9 Command and control, decision graphs, and deconfliction (`sim/c2.py`)

Until this layer existed every unit executed its template perfectly and instantly. Now every
decision passes through four steps that differ by nation, and the differences are ranges to be
tested, not facts.

**Five C2 variables per battalion lineage** (`C2Profile`):

| | τ latency (min) | p_init initiative | latitude | net reliability | sync |
|---|---|---|---|---|---|
| US mission command | 5 | 0.80 | 0.80 | 0.90 | 0.85 |
| Russia directive control | 18 | 0.25 | 0.25 | 0.70 | 0.75 |
| China phase-locked systems C2 | 9 | 0.40 | 0.40 | 0.85 | 0.85 |
| Iran, Artesh | 20 | 0.30 | 0.30 | 0.55 | 0.55 |
| Iran, IRGC | 5 | 0.85 | 0.90 | 0.50 | 0.35 |
| North Korea centralized control | 22 | 0.15 | 0.15 | 0.50 | 0.60 |

Meanings: a trigger is **observed** by the brigade with probability `net` per minute (halved if
the HQ company is destroyed); the order arrives after a lognormal **latency** with mean τ
(doubled without the HQ); meanwhile the subordinate that sees the trigger itself may **act on
intent** each minute with hazard `p_init/τ`; the action is bounded by **latitude** (bypass an
obstacle, exploit past the objective) and taxed by **sync** (clearance of fires across a
boundary succeeds at once with probability sync, else waits about τ/3; friendly fire out of
sector scales with 1 − sync). Iran fields two lineages: the last maneuver battalion is IRGC,
the rest Artesh, and coordination across the two multiplies sync by 0.5. `c2="ideal"` sets
τ = 0, p_init = latitude = net = sync = 1 and reproduces the static templates.

**Decision graphs** (`GRAPHS`): each nation's plan answers the same triggers differently. North
Korea is not in the table below to keep it readable: its reserve goes in on the pre-planned axis
(as China's does), it consolidates on the objective, breaches rather than bypasses, pauses for
fires only at 5% of stock, and does not shift priority of fires. It has one lineage.

| Trigger | US | Russia | China | Artesh / IRGC |
|---|---|---|---|---|
| lead battalion under 60% or broken, or 2 h elapsed → commit reserve | to the axis making the most progress | to the axis that stalled | on the pre-planned axis | stalled axis / most progress |
| objective seized (sequel) | exploit 30 min toward the depth objective | consolidate | consolidate | consolidate / exploit |
| obstacle contact | bypass through the nearest gap if latitude allows, else breach | breach | breach | breach / bypass |
| fires stock below threshold | pause 20 min at 15% | 10% | 15% | 10% / 5% |
| ≥ 4 enemy maneuver companies detected in one sector | shift priority of fires (×2) | shift | shift | no shift |
| defender (mobile scheme): forward battalion under 60% | counterattack toward the most advanced attacker, through the same observe–latency–initiative chain | | | |

Sectors, clearance and crowding: each maneuver battalion owns a y-band around its axis. A fire
mission on a target inside another battalion's sector needs that battalion's clearance; more
than two companies in a cell halves movement and raises artillery lethality by 30% per extra
company; a company out of its sector and in contact with friendlies nearby takes friendly-fire
losses at 0.003 per platform per minute × (1 − sync). Every decision, bypass and fratricide
event is logged for the replay replications (`BrigadeResult.c2_events`).

**The sensitivity study** (`scripts/c2_sensitivity.py`) is the guard against narrative
parameters: Latin hypercube over the five factors of one side across `C2_RANGES` (τ 2–30 min,
p_init 0.1–0.95, latitude 0.1–1, net 0.4–1, sync 0.3–1), GP with the Monte Carlo noise floor,
Saltelli/Jansen indices on P(objective seized). Report C2 claims as "τ moves P(win) by X over
its range" rather than "Russia loses because of its NCOs." A demonstration run (US attacker vs RU,
16 design points × 12 replications, about 10 minutes; **not committed** — regenerate with
`python scripts/c2_sensitivity.py --attacker US --defender RU`) spanned P(win) 0.33–0.75 across
the design but its metamodel had LOO R² below zero with a Monte Carlo noise share of 1.0, so the
tool refused to certify its indices (the raw ranking put `sync` first, `tau` second). That is
the correct behaviour: a study that can support a claim about C2 needs roughly 40 points ×
100 replications (about 3 hours at current speed). Do not quote the demonstration indices.

Runtime rose to 1.5–3 s per replication with this layer (per-company Python loops for sectors
and fratricide); vectorizing them is the first performance item.


### 19.10 Strength and proficiency (`att_proficiency`, `def_proficiency`)

A brigade comes to a fight with two numbers beyond its template. **Strength** scales how many
platforms it brings (`att_strength`, `def_strength`; 19.3). **Proficiency** says how well its crews
and staff use them. It was added for callers that track a unit's collective training and had been
forcing it into strength, as if an untrained brigade were only a smaller one.

Proficiency is above 0 and at most 1. At 1 nothing changes: every earlier result is reproduced
bit for bit (`test_proficiency_is_off_by_default_and_a_less_proficient_brigade_fights_worse`).
Below 1, four things get worse together, each in proportion. Equipment does not change.

| What | Where in the engine | At proficiency *e* |
|---|---|---|
| Aimed fire | shots a minute in the direct-fire exchange; attack aviation's kill chance | × *e* |
| Fire missions | the chance each minute that a free battery takes a mission; the pause after one | chance × *e*, pause ÷ *e* |
| Finding the enemy | the detection hazard, and the rate at which shooters acquire what is in front of them | × *e* |
| Decisions | the decision latency τ of the side's C2 lineages (19.9) | ÷ *e* |

Hit chance for an aimed shot, armor, ranges, obstacles and the plan are untouched.

**What this is and is not.** That the four fall in step, and each in proportion to one number, is
a modeling choice. No data sits behind it. It is a stand-in that lets a caller ask "what if this
brigade were less well trained" and get an answer that reaches more of the fight than hit chance.
A caller decides what proficiency means. One choice is a unit's training score over 0.85, the
public line for fully trained in Army Regulation 220-1 (2010), table 9-4.

**How many platforms is proficiency worth?** `scripts/proficiency_equivalence.py` measures one
number against the other. For a case (an adversary and a posture) it runs a full-proficiency U.S.
armored brigade at strengths 1.0 down to 0.5, then a full-strength one at proficiencies 0.85, 0.7,
0.55 and 0.4, and for each proficiency finds the strength that gives the same outcome. The
outcome is the margin (adversary loss share minus U.S. loss share); the share of fights won is
reported beside it and saturates sooner. It then fits *p* in *s\** = *e*^*p*, with an interval
from resampling the repetitions. Lanchester's square law, for aimed fire in a simple duel, gives
*p* = 0.5: crews half as effective are worth 71% as many. His linear law gives 1.

**Result** (`runs/proficiency_equivalence.json`, U.S. armored brigade, 48 fights a point, one
synthetic ground, seed 0). Each cell is the strength a fully proficient brigade would need to do as
well, by margin:

| Case | *e* = 0.85 | 0.70 | 0.55 | 0.40 | power *p* | 90% interval |
|---|---:|---:|---:|---:|---:|---|
| Defending against a Russian brigade | 0.95 | 0.92 | 0.74 | 0.66 | 0.45 | 0.42 to 0.50 |
| Two brigades attacking a Russian brigade | 0.88 | 0.73 | 0.67 | ≤ 0.50 | 0.75 | 0.72 to 0.78 |
| Defending against a Chinese brigade | 0.79 | 0.76 | 0.74 | 0.63 | 0.55 | 0.45 to 0.61 |

Pooled over the three, *p* is 0.58 by margin and 0.48 by share of fights won.

What it says. On the defense, proficiency is worth about what the square law says: crews 40% as
proficient fight like a brigade at about two thirds strength. On the attack it is worth more, about
halfway to the linear law, and the last cell is clipped at the weakest baseline run, so 0.75 is a
floor. That is the direction one would expect: an attack leans harder on finding the enemy and on
decisions arriving in time, and those are two of the four things proficiency slows.

What it does not say. Three cases, one brigade type, one ground. The baseline curves are steppy at
48 fights a point (defending against Russia, strengths 0.5 and 0.6 are level, and so are 0.8 and
0.9), so single cells move by a tenth of strength with the seed; the fitted power is steadier than
any cell. The intervals resample repetitions only. They carry no doubt about the four
proportional slowdowns, which is where the real doubt is. And all of it is a property of this
model with notional parameters. It says what kriegmate does with proficiency, not what training
is worth to an army.


---

## 20. Adaptive plans: branches, sequels and battle drills

### 20.1 What it adds

Without adaptation both sides execute their plan to the end: Blue drives its routes, the SBF
stays put, Red fights from the positions it was given. With adaptation on, each side fights the
plan until the fight goes against it, then works through **action, reaction and counteraction**
(FM 5-0 wargaming; FM 3-0 branches and sequels; ATP 3-21.8 battle drills). A trigger fires on
something the owning leader can see; an order follows after a decision latency; the unit executes
a branch; the other side can see that and answer it.

`sim/adapt.py` holds the configuration (`AdaptConfig`, with `DOCTRINE` = every drill on and
`NONE` = every drill off); the mechanics are in `sim/engine.py` under `if ad:`; the alternate
routes and positions are built by `Scenario.alt_tables` / `Scenario.adaptive_tables`.

**Adaptation is a switch.** `simulate(..., adapt=None)` is the default and is the calibrated
engine. `simulate(adaptive_tables(armor), ..., adapt=NONE)` is bit-identical to it for all four
COA pairs (`test_adaptation_off_reproduces_the_planned_fight`). No calibrated parameter is
touched; the drills add their own notional values on top.

### 20.2 The drills

**Every threshold and latency below is notional.** They are chosen to be plausible on the
company-team time scale (fights here are decided in about five minutes) and are not fitted to
anything.

| Side | Drill | Trigger | Action | Notional values |
|---|---|---|---|---|
| Blue | react to contact (ATP 3-21.8 battle drill) | a Blue element is suppressed or killed | every Blue fighting element within the radius halts and takes cover, then resumes | radius 150 m, 30 s down, exposure ×0.6; immediate |
| Blue | counterfire (report, call for fire) | a Red team fires and Blue has it in the shared picture | the next fire mission prefers that shooter | weight ×4; immediate |
| Blue | shift SBF (branch) | the SBF tanks have had no target for 30 s while Red is engaging, or half the SBF tanks are lost | surviving SBF tanks move to the alternate SBF position | latency 45 s (company commander) |
| Blue | flank (branch) | before the decision point, 2 fighting units lost or 2 infantry carriers suppressed at once | carriers not yet at the decision point take the flank approach and dismount off the objective's flank | latency 45 s |
| Blue | break contact (battle drill / branch) | 40% of Blue fighting units lost and no infantry within 200 m of the objective | every Blue fighting element withdraws along its route; the attack ends (scored as a Blue failure, `cause` 1, `broke_contact` 1) once each has pulled back 300 m or reached its start | latency 45 s |
| Red | displace (drill) | an AT team has been suppressed twice | it leaves its position (cannot fire, exposed and moving) for 60 s, then fights from its alternate; Blue loses its track | latency 15 s (team leader) |
| Red | reorient (counteraction) | Red sees Blue infantry on the flank approach past the decision point | Red infantry teams displace to supplementary positions covering that flank | latency 60 s (platoon leader) |

Latencies are lognormal per decision with the stated mean and log-sd 0.5, drawn from two new
substreams, `adapt_b` and `adapt_r`, appended to `engine.STREAMS` so every existing stream keeps
its draws (section 11). Red's reorientation can only answer a Blue flank; it never comes first
(`test_red_reorients_only_in_answer_to_a_blue_flank`).

The two chains the drills form:

- **SBF suppresses an AT team** (action) → **the team displaces** (reaction) → **the SBF loses its
  targets and shifts** (counteraction).
- **The assault stalls** (action) → **the infantry flank** (branch) → **Red reorients to the
  flank** (reaction) → **Blue breaks contact** if that fails (sequel).

Not built: committing a reserve (the company-team roster has none) and a phase-line timing
trigger (in this scenario the SBF is set about a minute before the infantry dismount, so timing
never binds). The brigade engine (section 19) is unchanged; its C2 layer (19.9) is separate.

### 20.3 Alternate routes and positions (`Scenario.alt_tables`)

Built with their own random generator (`[seed, 7]`), so asking for them never moves the plan
(`test_asking_for_alternates_does_not_move_the_plan`).

- **Flank node.** A vehicle-reachable point 450 m to one side of the attack axis, on the side the
  Red primary positions see least.
- **Blue variant 1.** Infantry carriers: the planned route up to a decision point 900 m from the
  objective, then mounted to the flank node and on foot to the objective. SBF tanks: the planned
  route to the SBF, then on to the alternate SBF (at least 150 m from the planned one, within 60°
  of the axis, scored against both primary and alternate Red positions). Other units keep their
  planned route. Variant 1 copies variant 0's cells and line-of-sight values up to the branch
  point, so a unit that switches mid-route is exactly where it was.
- **Red position W = 1.** AT teams: an alternate position scored like the primary (frontal),
  excluding the primaries. Infantry teams: a supplementary position scored toward the flank.

Tables gain a variant axis: `xy (V, NB, K, 2)`, `visR (V, NB, K, NR, W)` and so on; the engine
gathers with each replication's current variant per unit.

### 20.4 What it shows (`scripts/adaptive_compare.py`, `runs/adaptive.json`)

n = 2000 per arm, seed 20261201, recon and fires on, demo ground, best-scored plan; every arm is
a common-random-number pair with the adaptation-off arm. Committed:
[`runs/adaptive.json`](../runs/adaptive.json), [`runs/adaptive_manifest.json`](../runs/adaptive_manifest.json)
(git 297d729, clean source). About 10 minutes on a four-core cloud machine.

**Headline: P(Blue win), off → both sides adapting, paired difference [95%].**

| Blue vs Red | off | both adapt | difference | Blue only | Red only | Blue losses off → on | broke contact |
|---|---|---|---|---|---|---|---|
| SBF vs Early | 0.316 | 0.310 | −0.005 [−0.023, +0.012] | −0.049 | +0.033 | 4.76 → 4.22 | 26% |
| SBF vs Late | 0.699 | 0.765 | +0.067 [+0.050, +0.083] | −0.001 | +0.061 | 3.07 → 2.60 | 6% |
| Maneuver vs Early | 0.302 | 0.323 | +0.021 [+0.001, +0.040] | −0.024 | +0.040 | 4.81 → 4.12 | 29% |
| Maneuver vs Late | 0.643 | 0.787 | +0.143 [+0.125, +0.162] | +0.099 | +0.072 | 3.41 → 2.70 | 5% |

**It changes the COA ranking against a Late defense.** Maneuver − SBF is −0.055 [−0.076, −0.034]
off (SBF ahead, as in the README's worked result) and +0.022 [+0.003, +0.041] with both sides
adapting (Maneuver ahead). Against Early it moves from −0.013 to +0.013, neither interval
excluding zero. So the worked result holds for a fight where nobody adapts, and not for one where
both do, under these notional drills.

**Which drills matter** (each drill alone, difference in P(win) from off):

| Drill alone | SBF/Early | SBF/Late | Man./Early | Man./Late |
|---|---|---|---|---|
| react to contact | +0.083 | +0.053 | +0.109 | +0.141 |
| counterfire | +0.007 | +0.004 | +0.009 | −0.002 |
| shift SBF | −0.032 | −0.020 | — | — |
| flank | −0.004 | +0.002 | −0.009 | −0.001 |
| break contact | −0.073 | −0.035 | −0.054 | −0.013 |
| displace (Red) | +0.033 | +0.061 | +0.040 | +0.072 |
| reorient (Red) | 0 | 0 | 0 | 0 |

Read honestly:

- **React to contact is most of Blue's gain.** Halting in cover after contact cuts Blue's
  exposure when it is most likely to be seen; it is the largest single effect everywhere.
- **Break contact trades wins for survivors.** It ends fights Blue might still have won, so it
  lowers P(win) (by 0.04–0.12 relative to the full set without it) and lowers Blue losses. That is
  its purpose; whether the trade is right is a commander's call, not the model's. It is also why
  Blue adapting alone lowers P(win) against Early. At a 60% loss threshold the full set's gain
  rises to +0.10 to +0.18.
- **Red's displacement helps Blue.** With these values an AT team gives up 60 s of fire and
  moves exposed to save itself, and that costs Red more than it buys. (Displacement alone was
  run only at 60 s; the 30 s and 120 s rows below vary it inside the full set.) A Red that displaces is a more realistic Red, and the model says that
  realism here favours the attacker; the values are notional, so treat that as a finding about
  the trade, not about any real defense.
- **Shifting the SBF slightly hurts Blue**: the tanks stop shooting while they move, and the
  alternate is not much better ground. Flank and counterfire are near zero on their own.
- **Reorient alone is exactly zero** because it only answers a flank; with the flank on, Red
  reorients in 18–25% of the fights Blue flanks, and never without one.
- Sensitivity of the full set (latencies ×0.5 and ×2, displacement 30 and 120 s): against Late
  the gain stays within 0.02 of the headline (+0.050 to +0.084 for SBF, +0.130 to +0.155 for
  Maneuver); against Early it moves around zero (−0.024 to +0.058), so the Early results are not
  robust to the notional latencies. All sensitivity rows are in the JSON.

**Chains.** Against Early, Blue flanks in 71–72% of fights and Red reorients in 20–24% of those;
against Late, 25–28% and 18–25%. Of the SBF shifts, 29% (Early) and 58% (Late) come after a Red
displacement, the action–reaction–counteraction chain above. Fights where Red reoriented were
won by Blue more often than flanks overall (0.49–0.69 against 0.27–0.63), partly because Red only
reorients once the flank has got far enough to be seen.

### 20.5 Limits

- Every drill value is notional, and the effects above are statements about these values on one
  plan, one ground and one scenario. The section 10.1 caveat applies: rankings here depend on the
  plan.
- Triggers use what the owning leader could plausibly see, but there is no explicit reporting
  delay beyond the decision latency, and no friction in how a branch is executed.
- Each branch is one fixed alternative (one flank, one alternate SBF, one alternate position per
  Red team). Leaders do not choose among several.
- No reserve, counterattack, or Red indirect fire; no smoke to cover a displacement or a
  withdrawal.
- The calibration ladder (section 8) was climbed with adaptation off; nothing here is calibrated.
