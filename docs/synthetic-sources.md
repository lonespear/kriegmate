# Synthetic rung-1 reference data

Rung 1 of the calibration ladder (the tank-versus-AT-team duel) needs reference data. Three kinds
could one day supply it: published hit and kill curves, runs of a higher-fidelity model on the same
duel vignettes, and instrumented training logs. None is in hand, so this repository builds a
synthetic stand-in for each one, with the properties that make the real thing hard to use:
sampling error, a model that is not kriegmate's, and a record that is not the event.

**Everything here is synthetic and notional. No dataset describes a real weapon, unit or
exercise.** Hit and kill values were deliberately not researched from weapons data; they are the
repository's own notional values (the hidden rung-1 truth in `scripts/calibrate_ladder.py`), so a
calibration against them has a known answer. Detection and data-quality values are taken from the
open electro-optics and training-instrumentation literature wherever a public source exists, and
flagged where none does. Sources were read through web summaries; check a number against the
original report before quoting it.

Code: `sim/sources/` (`curves.py`, `hifi.py`, `instrumented.py`, `frozen.py`, `registry.py`).
Frozen data: `data/synthetic_rung1/`, hash-checked on load like the demo ground, with
`manifest.json` recording seeds, parameter hashes, the terrain hash and the commit.
Regenerate: `python scripts/make_synthetic_sources.py --docs`, then paste the printed hashes into
`FROZEN` in `sim/sources/frozen.py`. Use in a history match:
`sim.sources.frozen.reference("hifi")` returns a `TableReference` keyed `demo25`, for the rung-1
vignette `rung_vignettes(1, half=2000)` on `demo_terrain()`.

Each parameter below carries a grounding label:

- **cited**: taken from a named public source.
- **repo**: one of kriegmate's own notional values. Not externally grounded, by design.
- **chosen**: a judgement call; the reasoning column says what it was chosen to do.

## Source 1: published hit and kill curves

`curves_hit.csv` holds P(hit) at ten ranges from 250 to 2500 m for each shooter-target pair, on a
stationary, fully exposed target, each from a 40-round "trial" and rounded to two decimals, with
the binomial standard error a printed figure would show. `curves_pk.csv` holds P(kill | hit) from
60 hits per pair. The curve comes from a bias-plus-random error model on a square target, not the
engine's circular-normal form, so the engine cannot fit it exactly, and each point's trial draws
its own bias, so points scatter about the curve by more than their stated error.

The only rung-1 vignette metrics these curves inform directly are the two kill-per-hit ratios, so
`curves_reference.csv` holds just those. A vignette's hit rate by range band depends on how exposed
the target is on that ground, which a full-exposure curve does not know; use
`curves.curve_implausibility` to score the aim-error parameters against the curves themselves.

<!-- params:curves -->
| parameter | value | unit | grounding | source | reasoning |
|---|---|---|---|---|---|
| `theta0_tank` | 0.00025 | rad | **repo** | scripts/calibrate_ladder.py TRUE_THETA[1] | Hidden truth the rung-1 ladder test recovers; total angular error of the curve. |
| `theta0_at` | 0.0005 | rad | **repo** | scripts/calibrate_ladder.py TRUE_THETA[1] | As above, for the AT team's weapon. |
| `pk_tank_at` | 0.7 | prob | **repo** | scripts/calibrate_ladder.py TRUE_THETA[1] | P(kill | hit), tank on AT team. |
| `pk_at_tank` | 0.5 | prob | **repo** | scripts/calibrate_ladder.py TRUE_THETA[1] | P(kill | hit), AT team on tank. |
| `area_tank` | 6 | m^2 | **repo** | sim/units.py default_params area[TANK] | Presented area of the tank target; the curve uses a square of this area. |
| `area_at` | 1 | m^2 | **repo** | sim/units.py default_params area[R_AT] | Presented area of the AT team; square of this area. |
| `bias_share` | 0.3 | fraction of error variance | **chosen** | none | Share of total aim-error variance that is a fixed bias (same for every shot of a trial) rather than round-to-round. Real error budgets have both; 0.3 is a middle value that makes the curve visibly non-circular-normal without dominating it. Not researched. |
| `ranges_m` | [250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500] | m | **chosen** | none | Range points a printed curve typically shows, out to the 2500 m engagement limit in default_params RMAX. |
| `shots_per_point` | 40 | rounds | **chosen** | none | Firing-trial size behind each curve point. Gives a binomial standard error of 0.05-0.08 mid-curve, the order of uncertainty a curve read off a figure plausibly carries. Not researched; trial sizes are rarely published. |
| `hits_for_pk` | 60 | hits | **chosen** | none | Number of hits behind each P(kill | hit) estimate (SE about 0.06). |
| `read_off_decimals` | 2 | decimals | **chosen** | none | Values read off a printed figure are reported to two decimals. |
<!-- /params -->

## Source 2: higher-fidelity model runs

`hifi_runs.csv` (one row per duel), `hifi_shots.csv` (one row per shot) and `hifi_reference.csv`
(the rung-1 metrics) come from a separate duel model run on the same ground and Red positions as
kriegmate's rung-1 vignette, 800 duels on each of three sampled Red plans. It adds the mechanics a
higher-fidelity model would have and kriegmate's tick engine does not: detection from the
ACQUIRE/Johnson-criteria acquisition model with the Night Vision Lab search-time model, detection
times and ranges, a shot cueing the other side, 1 s time steps with gamma-distributed lay and
reload times, a fixed aim bias per engagement (so shots in one duel are correlated), and a missile
with a time of flight that needs its gunner alive until impact. Its hit and kill truths equal the
rung-1 hidden truth, so any shift in what history matching recovers is the structural difference
between the two models. Detection times and ranges are in `hifi_runs.csv` for rung 2, which
calibrates detection; rung 1 does not use them.

<!-- params:hifi -->
| parameter | value | unit | grounding | source | reasoning |
|---|---|---|---|---|---|
| `theta0_tank` | 0.00025 | rad | **repo** | scripts/calibrate_ladder.py TRUE_THETA[1] | Total stationary aim error (bias plus random) of the tank. |
| `theta0_at` | 0.0005 | rad | **repo** | scripts/calibrate_ladder.py TRUE_THETA[1] | Total stationary aim error of the AT team. |
| `pk_tank_at` | 0.7 | prob | **repo** | scripts/calibrate_ladder.py TRUE_THETA[1] | P(kill | hit). |
| `pk_at_tank` | 0.5 | prob | **repo** | scripts/calibrate_ladder.py TRUE_THETA[1] | P(kill | hit). |
| `theta_s_tank` | 0.0005 | rad | **repo** | sim/units.py default_params theta_s[TANK] | Extra random error when the tank fires on the move. |
| `theta_t_at` | 0.0003 | rad | **repo** | sim/units.py default_params theta_t[R_AT] | Extra random error when the AT team engages a moving tank. |
| `area_tank` | 6 | m^2 | **repo** | sim/units.py default_params area | Target is a square of this area. |
| `area_at` | 1 | m^2 | **repo** | sim/units.py default_params area | Target is a square of this area. |
| `bias_share` | 0.3 | fraction of error variance | **chosen** | none | Share of aim-error variance that is a fixed bias per engagement. Same value as source 1, so the two sources agree on the weapon. Not researched. |
| `rmax` | 2500 | m | **repo** | sim/units.py default_params RMAX | Maximum engagement range, both sides. |
| `ammo_at` | 3 | missiles | **repo** | sim/units.py default_params ammo[R_AT] | AT team's load. |
| `red_posture` | 0.6 | exposure multiplier | **repo** | sim/units.py default_params red_posture | Prepared position reduces the AT team's exposed height. |
| `speed_tank` | 5 | m/s | **repo** | sim/units.py default_params speed[TANK] (75 m per 15 s) | Open-ground speed, times the route's terrain speed factor. |
| `shot_interval_tank` | 16.4 | s | **repo** | derived from default_params fire_rate[TANK] = 0.6 per 15 s: 15 / -ln(1 - 0.6) | Mean time from detection to first shot and between shots, matched to the engine's mean rate so timing differs in shape, not in mean. |
| `shot_interval_at` | 42.1 | s | **repo** | derived from default_params fire_rate[R_AT] = 0.3 per 15 s: 15 / -ln(1 - 0.3) | Mean engagement cycle of the AT team, as above. |
| `interval_shape` | 4 | gamma shape | **chosen** | none | Gamma shape 4 (coefficient of variation 0.5): crew drills make intervals more regular than the exponential the engine implies (shape 1). Not researched. |
| `missile_speed` | 200 | m/s | **chosen** | none | Notional mean flight speed so a 1 km shot takes 5 s. Deliberately not researched; only its order of magnitude (seconds of flight) matters for the mechanic. |
| `n50_tank_target` | 0.75 | cycles | **cited** | NVESD thermal-imager practice, detection N50 = 0.75 (revised from Johnson 1958's 1.0): Leonardo DRS white paper 'The Truth About Range Data' (MR-2014-10-683); Lombardo, Photonics 1998; low-clutter value in O'Kane et al., RTO-MP-SCI-145, 2004 | Cycles across the critical dimension for a 50% chance of detecting a tank in the open. |
| `n50_at_target` | 1.5 | cycles | **cited** | O'Kane, Page, Wilson & Bohan, 'Cycle Criteria for Detection of Camouflaged Targets', RTO-MP-SCI-145, 2004 (moderate clutter: 1.5) | A dug-in, camouflaged AT team is a camouflaged target in moderate clutter. |
| `acquire_e0` | 2.7 | - | **cited** | ACQUIRE target transfer probability function, E = 2.7 + 0.7 N/N50 (O'Kane et al. 2004; also restated in US Patent 7,149,652) | TTPF exponent intercept. |
| `acquire_e1` | 0.7 | - | **cited** | As above | TTPF exponent slope. |
| `search_k` | 3.4 | s | **cited** | NVL search model, P(t) = P_inf (1 - exp(-t / tau)), tau = 3.4 / P_inf s per field of view (Nicoll & Hsu, IDA Paper P-3036, 1995; origin Howe, IR&EO Systems Handbook vol. 4, 1993) | In a changing scene the model is applied as a hazard P_inf / tau = P_inf^2 / 3.4 per second, the static model's initial rate. Nicoll & Hsu note 3.4 / P_inf fits poorly when P_inf is low; at duel ranges P_inf is near 1 here. |
| `fc_tank` | 8 | cycles/mrad | **chosen** | Nyquist limit 1 / (2 IFOV) with IFOV = pixel pitch / focal length (method: DRS white paper above); value is a generic narrow-field thermal sight, IFOV about 0.06 mrad | Weakly grounded: no public source gives a vehicle sight's resolution, so the number is derived from a generic 640-pixel imager across a 2 degree field. |
| `fc_at` | 4 | cycles/mrad | **chosen** | Same method, man-portable sight, IFOV about 0.12 mrad | Weakly grounded, as above: a smaller, lighter sight resolves about half as finely. |
| `dc_tank` | 2.3 | m | **cited** | Generic vehicle critical dimension 2.3 m (sqrt of viewed area rule, D'Agostino; DRS white paper; Lombardo 1998) | Critical dimension of the tank target. |
| `dc_at` | 0.75 | m | **chosen** | Standing person 1.8 m x 0.5 m gives 0.95 m (DRS white paper); a team in a fighting position shows less | Weakly grounded: 0.75 m is a judgement for two people partly below ground; the exposure fraction from the terrain then shrinks it further (critical dimension times the square root of the visible fraction). |
| `n_fov_tank` | 6 | fields of view | **chosen** | tau_FOR about n x tau_FOV (field-of-regard search, Edwards, Vollmerhausen, Driggers & Grove, Proc. SPIE 5076, 2003; exact constants not obtained) | A 60 degree search sector scanned with a 10 degree wide field: about 6 fields. Weakly grounded. |
| `n_fov_at` | 3 | fields of view | **chosen** | As above | The AT team watches a narrower, pre-planned engagement area, about 3 fields. Weakly grounded. |
| `p_cue` | 0.5 | prob per shot | **chosen** | none | Chance that a shot (muzzle flash or launch signature) gives away an undetected shooter. Not researched; set so a first shot that misses usually, not always, reveals the shooter. |
| `dt` | 1 | s | **chosen** | none | Time step; short against every interval above. |
| `max_minutes` | 30 | min | **repo** | sim/vignettes.py rung_config(1) | Time limit of the rung-1 vignette. |
<!-- /params -->

## Source 3: instrumented training logs

`instrumented_events.csv` is a fire-event log (exercise, time, shooter, recorded range, hit,
kill), `instrumented_exercises.csv` the casualty status at the end of each recorded duel, and
`instrumented_reference.csv` the rung-1 metrics an analyst would compute from those two files. The
duels are the source-2 model with one training artifact: a hit only counts if the target's laser
detectors register it, less often when the target is partly hidden, and an unregistered hit leaves
the target fighting. The record then loses whole duels, drops and garbles events, pairs only some
shots to a target with a range, adds position error with occasional spikes to recorded ranges,
rounds times to the position-update interval, and samples Red plans unevenly (131 duels recorded
of 142 fought).

<!-- params:instrumented -->
| parameter | value | unit | grounding | source | reasoning |
|---|---|---|---|---|---|
| `p_register` | 0.865 | prob | **cited** | Markowitz et al., I/ITSEC 2020 paper 20297: 85-88% of shots produced a detector response out to 100 m over 4,700+ trials | Moderately grounded: the only measured registration rate found, and for an area weapon, not a direct-fire laser; taken as the registration rate at full exposure. |
| `register_power` | 0.5 | exponent | **chosen** | qualitative: GAO/NSIAD-86-130 (1986); OTA-ISC-537 (1993); MILES 2000 ORD (1996) | Registration falls as the target is hidden (laser blocked by foliage, dust, smoke). No rate is published; registration ~ exposure^0.5 halves at a quarter exposure. |
| `mean_exercises_per_plan` | 80 | duels | **chosen** | none | Mean recorded duels per Red plan; about 240 in all, a few rotations' worth. |
| `nb_dispersion` | 2 | negative-binomial k | **chosen** | none | Unequal sampling: counts per plan vary with coefficient of variation about 0.7, since which situations a rotation records is not designed. Not researched. |
| `p_record_lost` | 0.1 | prob per duel | **chosen** | qualitative: GAO/NSIAD-86-130 (vehicles in valleys and trenches lost; some firings, hits and kills not collected); Kemper, ARI CR 96-83 (1996), system breakdowns | No rate is published; 10% is a judgement for a modern system. |
| `p_event_late` | 0.064 | prob per fire event | **cited** | Briscoe, ARI Research Note 87-12 (1987): events delayed past 25 s are discarded; 87.4%, 93.6% and 98.7% kept in three battles (middle value used) | 1980s system; strong as a measurement, weak as a modern rate. |
| `p_event_garbled` | 0.0085 | prob per fire event | **cited** | Briscoe 1987: 3,889 of 456,009 messages garbled or invalid | As above. |
| `p_paired_tank` | 0.45 | prob per fire event | **cited** | East, NPS thesis (1991): range recorded for about 45% of tank main-gun shots (test range, not NTC) | Share of the tank's fire events paired to a target with a range. |
| `p_paired_at` | 0.25 | prob per fire event | **cited** | Viana, NPS thesis (1992): about 75% of engagement-range records unusable (test range) | Weakly grounded for this weapon: East found far lower pairing for some weapons (4%); 25% is the general rate. |
| `sigma_pos` | 10 | m per axis per player | **cited** | Young, NPS thesis (1991): 1980s range system about 5 m with extra effort, GPS projected about 10 m for moving vehicles; Cady, RAND RGSD-406 (2018): 'on the order of meters' | Range error is the difference of two players' errors, SD sqrt(2) x 10 = 14 m. |
| `p_spike` | 0.02 | prob per paired event | **chosen** | Viana 1992 (position tracks show jitter, large spikes and gaps) | Spike structure is documented; its rate is not, so 2% is a judgement. |
| `spike_sd` | 250 | m | **chosen** | Viana 1992 (structure only) | Spike size: enough to move a shot across a 500 m band edge. |
| `time_quantum` | 6 | s | **cited** | Cady 2018: positions updated up to every 6 s; Briscoe 1987: 5 s polling | Recorded event and end times are rounded to this interval. |
<!-- /params -->

## What rung 1 recovers from each source

`python scripts/make_synthetic_sources.py --rung1` history-matches the four rung-1 parameters on
the demo ground against each frozen source (300 replications per point, 60 points per wave, 3
waves, the default Bonferroni cutoff and discrepancy tolerance; one run, seed 0). Result:
[`runs/synthetic_rung1/rung1_recovery.json`](../runs/synthetic_rung1/rung1_recovery.json).
The hidden truth is theta0_tank = 2.5e-4, theta0_at = 5e-4, pk_tank_at = 0.7, pk_at_tank = 0.5.
Ranges are the last wave's not-ruled-out box.

| source | not ruled out | theta0_tank | theta0_at | pk_tank_at | pk_at_tank |
|---|---|---|---|---|---|
| curves, kill per hit only | 57/60 | 1.6e-4 to 7.7e-4 | 2.0e-4 to 1.35e-3 | 0.42 to 0.86 | 0.31 to 0.68 |
| curves, plus hit curves (max I < 3) | 11 points | 2.2e-4 to 3.0e-4 | 3.9e-4 to 6.0e-4 | 0.44 to 0.84 | 0.31 to 0.66 |
| hi-fi model runs | 33/60 | 1.7e-4 to 4.0e-4 | 2.1e-4 to 1.06e-3 | 0.67 to 0.86 | **0.33 to 0.41** |
| instrumented logs, taken at face value | 29/60 | **3.9e-4 to 6.9e-4** | **1.29e-3 to 1.43e-3** | **0.53 to 0.64** | 0.35 to 0.60 |

Bold ranges exclude the truth.

- **Curves** alone barely constrain a duel: two kill ratios leave nearly the whole prior. Scored
  against the hit curves at full exposure they pin both aim errors close to the truth, which is
  how this kind of data should be used.
- **Hi-fi runs** recover three of four, but put the AT team's kill probability at 0.33 to 0.41,
  not 0.5. The likely reason is structural: in the hi-fi duel a missile flies for seconds and is
  lost if the gunner dies first, so the AT team wins fewer duels than kriegmate's instant hits
  allow, and the only way kriegmate can match the outcomes is a less lethal AT team. That is the
  model discrepancy a higher-fidelity reference is supposed to expose; it is not a calibration bug.
- **Instrumented logs** taken at face value get three of four wrong: unregistered hits read as
  worse aim and the missing hit events distort kill per hit. Calibrating against training data
  needs a model of the record (registration, pairing, dropout) between the simulation and the data.

## Grounding: strongest and weakest

Strongest: the detection model's form and constants (ACQUIRE transfer function, N50 values, the
3.4 / P_inf search constant), the 2.3 m vehicle critical dimension, and the instrumentation's event
loss, garbling and update interval (measured in ARI and NPS reports, though mostly on 1980s and
1990s systems).

Weakest: every hit and kill value (notional by design), the sight resolutions, the AT team's
critical dimension and the number of fields of view searched (derived, not published), laser
registration as a function of exposure (only qualitative sources), the pairing rate for the AT
weapon, the rate of lost duel records, position spikes, and the sampling design (counts per plan).
