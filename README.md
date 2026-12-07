# kriegmate — adversarial Monte Carlo COA analysis

**Which course of action is better, by how much, and how confident can we be?** This repository
answers that question the way an operations-research shop has to answer it: with a stochastic
combat simulation on real ground, paired comparisons on common random numbers, ranking-and-selection
with a stated error rate, variance-based sensitivity analysis, and a rung-by-rung calibration
procedure with an explicit path from notional parameters to fitted ones.

**Status: verified, not validated.** The estimators, the mechanics and the calibration machinery
are unit-tested and reproduce known answers. The combat model itself is *notional*: every
parameter, nation catalog and command-and-control profile is invented or derived from open
sources, and nothing here has been fitted to, or checked against, a real engagement or a
higher-fidelity reference model. Rungs 1–4 have been climbed against a synthetic truth (the
engine itself at hidden values), which tests the method, not the model; rung 5 tries to fit one
of this repository's engines against the other and finds that no single correction does.
**Do not use any number here operationally.** The contribution on offer is the analysis method,
not the answers.

The repository is new (first published 2026-09-17) and under active development.

---

## The worked result

Two Blue courses of action for a company-team attack on a prepared defense, on the offline demo
ground, run on **the same random numbers** so the comparison is paired:

| Blue COA | n | P(win) [95% Wilson] | Blue losses [95%] | minutes |
|---|---|---|---|---|
| **SBF** — armor supports by fire | 2000 | **0.701** [0.680, 0.720] | 3.06 [2.97, 3.15] | 4.5 |
| **Maneuver** — armor moves with the infantry | 2000 | **0.649** [0.628, 0.670] | 3.42 [3.34, 3.50] | 4.5 |

**Paired difference, P(win) SBF − Maneuver: +0.051, 95% CI [+0.031, +0.072].** SBF is better on
this ground and this scenario, by about five points of win probability, not by a landslide. The
interval excludes zero at n = 2000 per COA, and so does every one of seeds 2–5 (+0.035 to +0.042;
**not committed**, `python scripts/headline.py --seed N --out /tmp/h.json`).

**Common random numbers earned their keep:** the achieved correlation between the two COAs was
ρ = 0.49, and the paired variance of the difference was 0.507 of the independent variance. CRN
halved the variance, which is the same as doubling the replication budget.

Reproduce: `python scripts/headline.py --reps 2000`
(seed 1, tick 7.5 s, recon and fires on, Red "Late"). Committed artifacts:
[`runs/headline.json`](runs/headline.json) and
[`runs/headline_manifest.json`](runs/headline_manifest.json) (git SHA, parameter hash, terrain
hash, scenario config, library versions). The demo ground is loaded from a committed, hash-checked
file ([`data/demo_terrain_25m.npz`](data/demo_terrain_25m.npz)), so every machine runs on the same
ground; the result is identical with and without AVX-512 (checked on Linux by switching NumPy's
AVX-512 code paths off; not yet rerun on Windows).

> **Correction (2026-11-29).** Until now this section reported SBF 0.678 and a paired difference
> of +0.029 [+0.009, +0.050]. That number depended on the CPU. Several candidate support-by-fire
> cells tie on score, and NumPy's default sort orders ties differently on CPUs with and without
> AVX-512, so the tanks were sent to different SBF cells (8 of the 300 candidates tie at the top
> score of 1.0): the same seed and pinned libraries gave
> +0.029 without AVX-512 (the committed Windows run) and +0.013 [−0.008, +0.033] with it. Placement
> now breaks ties by candidate order on every machine (`sim/scenario.py`, `_greedy`), which picks a
> third set of equally scored cells; +0.051 is the result on that set. **That the effect runs from
> +0.013 to +0.051 depending only on which equally scored SBF cells the tanks get means it is
> sensitive to SBF position**, and this headline samples one plan, not the plan space.

> **Cell-size check (2026-11-29).** The +0.051 is the deterministic best-scored plan on the 25 m
> grid. Re-planning on finer grids gives +0.006 (12.5 m), +0.083 (6.25 m) and −0.028 (3.125 m),
> because the planner picks different cells on each grid. Holding every unit at the 25 m plan's
> positions and only refining the grid gives +0.051, +0.061, +0.080, +0.074: for *this plan* SBF
> is better at every cell size. Moving the tanks among near-best firing cells at 25 m gives
> −0.061. So the result is a statement about one plan, and SBF's edge depends on exactly where
> the tanks sit. Details under [Cell size and the COA ranking](#cell-size-and-the-coa-ranking).

> **Adaptive plans (2026-12-01).** This comparison has both sides execute their plan to the end.
> When both sides adapt (react to contact, shift the SBF, flank, break contact; Red displaces and
> reorients; notional triggers, [below](#adaptive-plans)), the ranking against this Late defense
> **reverses**: Maneuver − SBF goes from −0.055 [−0.076, −0.034] to +0.022 [+0.003, +0.041]
> (n = 2000, seed 20261201, [`runs/adaptive.json`](runs/adaptive.json)). The worked result is a
> statement about a fight where nobody adapts.

---

## The model at a glance

The entity engine is a tick-based stochastic **kill chain**. It is not a Lanchester model; there
are no Lanchester equations anywhere in this repository.

```
        ┌─ exposure ──────┐   terrain class, concealment, mounted/dismounted
        │                 v
 move ──┼─> DETECT ──> CHOOSE ──> HIT ──> KILL ──> SUPPRESS ──> BREAK
        │   hazard      target     P_H      P_K      state        Beta
        │   ~ visible   random-   circular-  by     for a few   breakpoint
        │   fraction    utility   normal    type    ticks       per element
        │               logit     aim error
        └─ line of sight over a DEM + OSM raster ─────────────────┘
```

Ground comes from OpenStreetMap ways and AWS Terrain Tiles, or from a synthetic generator for
offline work. Line of sight is sampled over the elevation grid with terrain-class height
contributions. Every random number is drawn from a **named substream**, so two COAs can be run on
identical draws for every mechanic they share.

The **aggregate brigade engine** (`sim/brigade.py`) fights brigades of five notional nations (U.S., Russia, China, Iran, North Korea) on a
30 km box. The U.S. has three brigade types (armored, Stryker, mobile; `--att-type` / `--def-type`,
[technical reference §19.2](docs/technical-reference.md#192-nation-catalogs-and-brigade-structure-simnationspy)). It is derived as a **mean-field (Poisson-thinned) limit of the same kill chain**
(see [Appendix A.19](docs/appendix-a-methodology.md)), then bias-corrected against the entity
engine on average (rung 5, below; the correction does not hold terrain by terrain). It is not
Lanchester either. Its results are in
[technical reference §19.4](docs/technical-reference.md#194-what-it-shows), every rate with a
Wilson interval and a replication count, from `runs/brigade_table.json`.

A brigade goes into a fight with two numbers besides its template: **strength**, how many
platforms it brings, and **proficiency**, how well its crews and staff use them. Proficiency below 1
slows aimed fire, fire missions, detection and decisions together; at 1 nothing changes. It is a
notional stand-in for collective training, for callers that track it
([technical reference §19.10](docs/technical-reference.md#1910-strength-and-proficiency-att_proficiency-def_proficiency)).

---

## Adaptive plans

By default both sides fight their plan to the end. Switch on adaptive plans
(`simulate(sc.adaptive_tables(armor), ..., adapt=DOCTRINE)`, or the **Adaptive plans** toggle in
the app) and each side fights the plan until it goes wrong, then works through action, reaction
and counteraction from doctrine (FM 3-0, FM 5-0, ATP 3-21.8):

| Side | Drill | Fires when |
|---|---|---|
| Blue | react to contact | a nearby friend is suppressed or killed: halt, take cover, resume |
| Blue | counterfire | a Red team fires and is seen: the next fire mission goes on it |
| Blue | shift SBF | the SBF has had no target while Red engages, or has lost half its tanks |
| Blue | flank | the approach is costing units or carriers are pinned before the decision point |
| Blue | break contact | 40% of fighting units are lost and no infantry is close to the objective |
| Red | displace | an AT team has been suppressed twice: move to its alternate position |
| Red | reorient | Red sees Blue infantry on the flank: move to supplementary positions |

Each order waits a decision latency (seconds for a drill, about a minute for a branch). **Every
trigger and latency is notional.** Off is bit-identical to the calibrated engine
(`tests/test_adapt.py`).

What it does on the demo ground (n = 2000, both sides adapting vs neither, paired):

| Blue vs Red | P(win) off → on | difference [95%] |
|---|---|---|
| SBF vs Early | 0.316 → 0.310 | −0.005 [−0.023, +0.012] |
| SBF vs Late | 0.699 → 0.765 | +0.067 [+0.050, +0.083] |
| Maneuver vs Early | 0.302 → 0.323 | +0.021 [+0.001, +0.040] |
| Maneuver vs Late | 0.643 → 0.787 | +0.143 [+0.125, +0.162] |

Blue losses fall in every case. React to contact is most of the gain; break contact trades wins
for survivors; Red displacing costs Red more fire than it saves under these values. Against
Late, adaptation reverses the SBF-over-Maneuver ranking of the worked result. Against Early the
effect is not robust to the notional latencies. Ablation, sensitivity and the action–reaction
chains are in
[technical reference §20](docs/technical-reference.md#20-adaptive-plans-branches-sequels-and-battle-drills).
Reproduce: `python scripts/adaptive_compare.py` (about 10 minutes).

---

## What is verified and what is not validated

| Claim | Evidence | Status |
|---|---|---|
| Hit probability is the circular-normal (Rayleigh) probability of hitting a target of area *A* | `test_hit_prob_matches_brute_force` | **verified** |
| Per-tick probabilities rescale correctly as 1 − (1 − p)^f | `test_tick_rescaling_keeps_units_sane` | **verified** |
| Wilson intervals hold their nominal coverage | `test_wilson_inside_unit_interval_and_covers` | **verified** |
| Kim–Nelson selects the best of four known Gaussian systems | `test_kn_selects_best_system` | **verified** |
| Kaplan–Meier and Aalen–Johansen recover exponential truths under censoring | `test_kaplan_meier_exponential`, `test_aalen_johansen_competing_exponentials` | **verified** |
| GP metamodel + Sobol recover a known additive function | `test_metamodel_and_sobol_on_known_function` | **verified** |
| History matching retains a hidden synthetic truth and shrinks the NROY volume | `test_history_match_keeps_truth_and_shrinks`, `runs/ladder_rung12/`, `runs/ladder_rung34/` | **verified** at rungs 1–4 (all 17 truths inside); the volume shrinks little at rungs 3–4 because most of their parameters barely move the outcomes |
| The NROY cutoff rules out the true parameters at about its stated rate (5%) however many outputs there are | `test_cutoff_rule_controls_false_rejection_of_the_truth`, `test_minimum_count_screen_drops_hit_rates_with_too_few_hits_or_misses`, `runs/truth_check_rung*.json` | **verified at rung 1** (4/100; old rule 10/100). **Close at rung 2**: 22/300 (7%) once hit rates with too few hits or misses are left out; 10/100 before, 24/100 under the old rule. Rung 3: 4/100 (fresh references). Rung 4: 3/50 with fresh references, but **19/100 against one reference draw**; rung 5 3/100 |
| The ladder carries lower-rung uncertainty up, and stops when nothing fits | `test_lower_rung_pool_is_carried_up_not_a_single_point`, `test_empty_nroy_stops_the_climb_and_names_the_output` | **verified** |
| Common random numbers reduce variance in a real paired comparison | `runs/headline.json` (ρ = 0.49, variance ratio 0.507) | **verified** |
| Discretization: 15 s ticks are not converged; 7.5 s and 3.75 s agree at 25 m cells; 25 m and 12.5 m agree at 3.75 s | `runs/convergence.json` | **verified** |
| The worked result's ranking (SBF ahead) holds at 25, 12.5, 6.25 and 3.125 m for its plan held fixed | `runs/cell_size_pinned.json` | **verified for that plan only**; re-planning on each grid flips it (`runs/cell_size_det.json`) |
| The aggregate engine, corrected, tracks the entity engine in loss fractions | `runs/rung5/stopped.json` | **false case by case**: agrees to ≈0.01 on average over six company fights, but defender losses miss by ±0.15 depending on the ground; no multiplier pair fits every case |
| Adaptive plans switched off reproduce the calibrated engine bit for bit, and Red reorients only in answer to a Blue flank | `test_adaptation_off_reproduces_the_planned_fight`, `test_red_reorients_only_in_answer_to_a_blue_flank` | **verified** |
| Any adaptive-plan trigger, latency, or the effect of adapting | `runs/adaptive.json` | **not validated — notional** |
| Any parameter value, nation catalog, C2 profile, or resulting P(win) | — | **not validated — notional** |
| Any statement about a real weapon system, unit, or army | — | **out of scope — do not quote** |

`pytest -q` → **101 passed in 4 min 50 s** (2026-12-03, Linux, Python 3.13; numpy, scipy and
scikit-learn at the `requirements-lock.txt` versions, pandas 3.0.5 and streamlit 1.68.0 in place
of the locked 2.3.3 and 1.64.0; includes the cutoff-rule, pool, stop-on-empty, same-ground and
line-of-sight sampling tests, the minimum-count screen test, the synthetic-source tests, the
parallel-scoring, resume and rung-5 tests, the adaptive-plan tests, the U.S. brigade-type
tests and the North Korea test; two-core cloud Linux machine with another job running, so the
time is not comparable with earlier runs). The last run on the full lock file was 97 passed in
4 min 18 s on 2026-12-01, before the three brigade-type tests and the North Korea test were
added. Not yet rerun on Windows.

**Synthetic rung-1 reference data.** Until real rung-1 data exists, `sim/sources/` builds a
synthetic stand-in for each of the three kinds it could come from (published hit and kill curves,
higher-fidelity model runs with detection, noisy instrumented training logs), frozen and
hash-checked under `data/synthetic_rung1/`. Hit and kill values are the repo's notional truth;
detection and data-quality values are cited from open literature where a source exists, and every
parameter is labelled cited, repo or chosen. Rung 1 recovers the truth from the curves, shifts the
AT team's kill probability against the hi-fi runs (structural discrepancy), and gets three of four
parameters wrong from the training logs taken at face value. See
[docs/synthetic-sources.md](docs/synthetic-sources.md).

---

## Verification evidence

### Discretization: tick and cell convergence

`python scripts/convergence.py --reps 1500` (seed 7, SBF, recon and fires, Red "Late", offline
demo ground). Regenerated on 2026-11-29 after the generator and line-of-sight fixes below (the
manifest records the commit); committed as [`runs/convergence.json`](runs/convergence.json) with
[`runs/convergence_manifest.json`](runs/convergence_manifest.json).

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

**The tick is converged at 7.5 s on the 25 m grid; a finer grid needs a finer tick.**

- *Tick.* At 25 m cells, P(win) moves 0.13 from 15 s to 7.5 s and only 0.002 from 7.5 s to 3.75 s
  (intervals overlap). The mechanism is simultaneity: within a tick every live unit fires,
  including units that die that tick, so longer ticks let more of Red's first volley land.
  `TICK_DEFAULT = 7.5` as a result, and 15 s runs are fast previews only.
  At 12.5 m cells the tick has *not* settled: 0.663 → 0.718 from 7.5 s to 3.75 s, with intervals
  that do not overlap.
- *Cell size, at a fixed plan-making procedure.* At 3.75 s the two grids agree (0.714 vs 0.718;
  Blue losses 2.97 vs 2.71). At 7.5 s they differ by 0.053, which is the 12.5 m grid's
  unconverged tick. The ranking of COAs is a separate question, answered below.

> **Correction (2026-11-29).** This section previously said the cell size was "not converged at
> all" and "the largest single numerical artifact in the model", with 12.5 m rows of
> 0.259 / 0.459 / 0.611 / 0.649. Most of that gap was a bug: the synthetic-ground generator
> scaled its random draws with the number of cells, so the 12.5 m demo ground had three more
> roads and its buildings in other places. It was different ground, not finer ground. Every draw
> is now made on a fixed 25 m reference grid (`sim/terrain.py`, `REF_CELL`), and the 25 m ground
> is byte-identical to before. Line of sight also now samples every half cell and keeps a fixed
> 18.75 m standoff at the ends, so fine grids are actually read at their own resolution; on the
> 25 m grid this changes nothing. The worked result above reproduces exactly.
> Two earlier corrections in this section (2026-09-18, and an update about tie-breaking that
> depended on AVX-512) were about the same 12.5 m rows; this one supersedes both, and they remain
> in the git history.

### Cell size and the COA ranking

`python scripts/cell_size.py` runs the paired SBF-vs-Maneuver comparison on the demo ground
(terrain seed 4) and five other synthetic terrains built by the same generator, at 25, 12.5,
6.25 and 3.125 m cells, tick 7.5 s, 2000 replications per COA per cell, common random numbers.
It was run four ways, which differ only in how the forces are placed. SBF − Maneuver in P(win),
demo ground:

| placement | 25 m | 12.5 m | 6.25 m | 3.125 m |
|---|---|---|---|---|
| best-scored plan, re-planned on each grid (`--plans 0`) | **+0.051** | +0.006 | +0.083 | −0.028 |
| the 25 m plan's positions held fixed on every grid (`--plans 0 --pin`) | **+0.051** | +0.061 | +0.080 | +0.074 |
| Red's best plan; tanks and OPs among near-best cells, 8 plans (`--sample blue --temperature 0.05`) | −0.061 | +0.029 | +0.051 | −0.025 |
| Red and Blue both sampled widely, 8 plans (`--temperature 0.5`) | −0.233 | −0.245 | −0.182 | −0.220 |

Every interval is about ±0.02. Results:
[`runs/cell_size_det.json`](runs/cell_size_det.json),
[`runs/cell_size_pinned.json`](runs/cell_size_pinned.json),
[`runs/cell_size_blue.json`](runs/cell_size_blue.json),
[`runs/cell_size_wide.json`](runs/cell_size_wide.json), each with a manifest.

**The ranking flips with the cell size when the plan is remade on each grid, and holds when the
plan is held fixed.** Re-planned, the sign changes between cell sizes on four of the six
terrains, the demo ground included. With every unit held at the same positions, the demo ground
keeps SBF ahead at every cell size (+0.051 to +0.080), and so does every other terrain whose
difference is clear of zero, except one where Blue almost never wins (terrain 12: P(win) 0.06 to
0.22). The flips therefore come from the planner choosing different cells on different grids,
not from sight lines being sampled on a grid, and an exact vector line-of-sight method would not
remove them.

**SBF's advantage on the demo ground belongs to particular firing cells.** Moving the tanks among
cells scored within about 0.1 of the best drops SBF from 0.701 to 0.601 at 25 m and puts
Maneuver ahead. When Red is sampled widely as well, Maneuver leads by about 0.2 on every
informative terrain at every cell size, but that averages over weaker Red defenses
(Maneuver P(win) 0.91 to 0.99), which is a different question from the worked result's.

**Levels are not converged.** With positions held fixed, SBF's P(win) on the demo ground goes
0.701 → 0.899 → 0.911 → 0.915 from 25 m to 3.125 m: settled from 12.5 m down there, but on other
terrains it is still moving at 3.125 m (terrain 15: 0.545 → 0.840). Part of the jump from 25 m is
that a defender placed on the 25 m grid loses some of its cover when snapped to a finer one.

**What this means for using the model.** A paired comparison is usable as a statement about a
stated plan: for the worked result's plan, SBF is better at every cell size. It is not, on this
evidence, a statement about which COA is better in general, because that answer depends on which
cells the tanks get and on how Red is placed. The next step is to define the plan distribution
explicitly, in world coordinates so it does not change with the grid, and report the comparison
over it, rather than to replace the line-of-sight method.

### Sensitivity: design, metamodel, Sobol indices

`python scripts/doe_sobol.py --rung 1 --design 24 --reps 300 --out runs/sobol_rung1.json`
(24-point maximin Latin hypercube, 300 replications per point, anisotropic-RBF GP with a
Monte Carlo noise floor, Saltelli sampling with Jansen's estimators). Committed as
[`runs/sobol_rung1.json`](runs/sobol_rung1.json).

| output | LOO R² | MC noise share | top total-effect index | second |
|---|---|---|---|---|
| P(win) | 0.86 | 0.04 | `pk_at_tank` 0.79 ± 0.02 | `theta0_at` 0.14 |
| Blue loss fraction | 0.86 | 0.04 | `pk_at_tank` 0.79 ± 0.02 | `theta0_at` 0.14 |
| Red loss fraction | 0.86 | 0.04 | `pk_at_tank` 0.74 ± 0.02 | `theta0_at` 0.17 |
| minutes to decision | 0.75 | 0.05 | `pk_at_tank` 0.61 ± 0.02 | `theta0_at` 0.28 |

The **trust rule is enforced in code**: `doe_sobol.py` prints
`(metamodel too noisy: indices are indicative only)` next to any output whose LOO R² is below
0.7, so an untrustworthy index cannot be quoted without the warning attached. At rung 2 with 200
replications the noise share rises to ≈0.7 and LOO R² falls near zero, and every output is
flagged. That refusal to certify is the point of the machinery.
(Rung-2 figures **not committed**; regenerate with `python scripts/doe_sobol.py --rung 2 --reps 200`.)

Reading: one parameter — the AT team's probability of killing a tank — carries most of the
variance in every outcome at this rung. If this model were ever to be calibrated against data,
that is the parameter the data has to pin down first.

### Calibration rungs 3 and 4: what bigger fights pin down

`python scripts/calibrate_ladder.py --rungs 3 4 --resume-from runs/ladder_rung12/state.json --jobs 4 --out runs/ladder_rung34`
climbs from the frozen rung 1–2 results (its pool of 55 parameter vectors) through the platoon
fight (rung 3: suppression and breakpoints) and the company-team fight (rung 4: fire-mission
rate with recon, detection bonus for firing). The reference is the engine itself at hidden
"true" values, so this tests the method, not the model. Committed as
[`runs/ladder_rung34/`](runs/ladder_rung34/).

- All 17 hidden values land inside the final pool's ranges; held-out coverage is 0.97.
- **Identified, partly:** the two breakpoint means keep 0.62 and 0.69 of their prior range.
- **Not identified:** the three suppression parameters (0.89–0.92 of the prior), the fire-mission
  rate with recon (0.97) and the firing detection bonus (0.99).
- **Rungs 1–2 after the climb:** nothing moved outside its earlier range; three parameters
  narrowed (`pk_rinf_inf` 0.96 → 0.76, `lam_blue` 0.95 → 0.77, `theta0_at` 0.69 → 0.54).
- **False rejection of the truth:** rung 3, 4/100 with a fresh reference each check; rung 4,
  3/50 with fresh references but 19/100 against the one reference draw the climb used. The cutoff
  controls the rate averaged over reference draws, not the rate given one unlucky draw
  ([§8.7](docs/technical-reference.md#87-what-the-demo-run-showed)).

Why the rung 3–4 parameters stay wide: `scripts/rung_sensitivity.py` swings each one across its
whole prior with everything else at the truth. The breakpoints move P(win) by 0.25–0.34 (10–25
standard errors at 600 replications); suppression, the fire-mission rate and the detection bonus
move it by 0.09 at most (3.5 standard errors at most), not much more than the cutoff of
3.65–3.82. More waves cannot fix that; a vignette where those mechanics decide the fight, or many more replications, can.

### Rung 5: correcting the aggregate engine against the entity engine

**No single correction makes the brigade engine agree with the entity engine.** Rung 5 now
history-matches the two kill-rate multipliers the same way rungs 1–4 are matched:
`python scripts/rung5_calibrate.py --jobs 2` runs the same company fight in both engines (three
synthetic terrains, US→RU and CN→IR, 900 entity replications per case) and rules out every
multiplier pair whose attacker or defender loss fraction misses any of the six cases by more than
Monte Carlo noise plus a 5% + 0.02 tolerance.

- **The method works where the answer is known.** With the brigade engine itself as the
  reference at hidden multipliers (0.7, 2.0), both land inside the not-ruled-out ranges
  ([0.567, 0.723] and [1.669, 2.049]), and the cutoff rules the hidden pair out 3 times in 100
  ([`runs/rung5/method/`](runs/rung5/method/)).
- **Against the entity engine, every pair is ruled out** in the first wave (smallest statistic
  3.83 against a cutoff of 3.00). The shipped correction (0.63, 2.54) is ruled out too (3.67).
- **Why:** the gap depends on the ground. At the shipped correction, the brigade engine's
  defender loss fraction is 0.15 too low on one terrain and 0.15–0.16 too high on another, in
  both nation pairings. Averaged over the six cases that is +0.007, which is why the old fit,
  which matched averages, reported agreement to about 0.01.
  ([`runs/rung5/stopped.json`](runs/rung5/stopped.json))

`data/aggregation_correction.json` is left as it was, so the brigade results
(`runs/brigade_table.json`) are unchanged, but read it as an average correction that is off by about ±0.15 in defender losses on any one
piece of ground. The uncorrected gap (P(win) +0.41, loss fractions −0.21 / +0.24) is in
`runs/rung5/log.txt`. This calibration only ever makes one of this repository's engines agree
with the other; it is not validation.

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.10+; results produced on 3.13
pip install -r requirements-lock.txt                  # exact versions; requirements.txt has bounds
python -m pytest -q                                   # 100 tests

streamlit run app.py                                  # company team, real or synthetic ground
streamlit run app_brigade.py                          # brigade vs brigade (US / CN / RU / IR; US armored, Stryker or mobile)

python scripts/headline.py                            # the worked result above
python scripts/convergence.py --reps 1500             # the convergence table above
python scripts/cell_size.py --plans 0 --pin --jobs 4  # the COA comparison at four cell sizes
python scripts/doe_sobol.py --rung 1 --design 24 --reps 300   # the Sobol table above
python scripts/brigade_table.py --reps 100            # the brigade pairing table
python scripts/compare_coas.py                        # Kim-Nelson selection over 8 Blue COAs
python scripts/adaptive_compare.py                    # adaptive plans on vs off, ablation, chains
python scripts/calibrate_ladder.py --truth-check 20    # history matching, rungs 1-2
python scripts/calibrate_ladder.py --rungs 3 4 --resume-from runs/ladder_rung12/state.json --jobs 4  # rungs 3-4
python scripts/rung_sensitivity.py --rung 3 --out runs/sens3.json   # which rung-3 parameters move outcomes
python scripts/rung5_calibrate.py --jobs 2             # rung 5: brigade engine vs entity engine
```

The apps work fully offline on synthetic ground. Real ground needs network access to Nominatim,
Overpass and AWS Terrain Tiles; if those are blocked the app says so and falls back offline.

Twenty lines of library use:

```python
from sim.terrain import demo_terrain
from sim.scenario import Scenario, ScenarioConfig
from sim.engine import simulate
from sim.stats import wilson, paired_ci, crn_gain

t = demo_terrain()
sc = Scenario(t, ScenarioConfig())
a = simulate(sc.tables("SBF"), "SBF", recon=True, fires=True, red_coa="Late", n=2000, seed=[1])
b = simulate(sc.tables("Maneuver"), "Maneuver", True, True, "Late", 2000, seed=[1])  # same seed
print(wilson(a.win.sum(), a.n), paired_ci(a.win, b.win), crn_gain(a.win, b.win))
```

---

## The analysis toolkit

Every method below is implemented, unit-tested, and derived in
[Appendix A](docs/appendix-a-methodology.md).

| Method | Where | What it buys |
|---|---|---|
| Wilson, delta-method and sup-t intervals | `sim/stats.py` | every rate and curve carries uncertainty |
| Common random numbers, named substreams, CRN diagnostic | `sim/engine.py`, `stats.crn_gain` | paired COA comparison at half the variance |
| Kim–Nelson ranking and selection | `stats.kn_select` | "COA *k* is best" with a stated error rate and indifference zone |
| Kaplan–Meier and Aalen–Johansen | `sim/stats.py` | fights that hit the time limit are censored, not dropped |
| Sequential sampling to a half-width | `stats.run_until` | stop when the answer is precise enough, not at a round number |
| Empirical-Bayes shrinkage | `stats.shrink_rates` | loss heatmaps that are not driven by one-replication cells |
| Latin hypercube design + stochastic-kriging GP | `sim/doe.py` | a metamodel that fits signal, not Monte Carlo noise |
| Saltelli/Jansen Sobol indices with a LOO R² > 0.7 trust rule | `doe.sobol_indices` | which parameter to measure first — and a refusal when the data cannot say |
| History matching: implausibility, NROY waves, held-out terrain coverage | `sim/calibrate.py` | a calibration procedure that reports what it cannot identify |
| Zero-sum LP game value with a bootstrap interval | `stats.solve_zero_sum`, `bootstrap_game_value` | a scheme-vs-scheme game value with an interval, not one COA pair |
| Red-plan outer loop over sampled defenses | `sim/scenario.py`, `scripts/compare_coas.py` | selection that is not conditional on one Red plan |
| Run manifests: git SHA, parameter hash, terrain hash, library versions | `sim/manifest.py` | any table can be traced to the code that made it |

---

## Limitations

**The model.**

- Every parameter is notional. Nothing is validated against a real engagement, a field trial, or
  a higher-fidelity model. The calibration ladder in
  [technical reference §8](docs/technical-reference.md#8-calibration-ladder) is the procedure for
  fixing this; no rung has ever been run against real reference data.
- **COA rankings depend on the plan, and the plan depends on the grid** (above). The planner
  picks different cells at different cell sizes, and on four of six test terrains that flips
  which COA wins. For a fixed plan the ranking holds across cell sizes, but levels still move
  (by up to 0.3 in P(win) between 25 m and 3.125 m on one terrain). Read the worked result as
  a statement about its plan.
- In the entity engine, Red does not counterattack or call its own fires. With adaptive plans
  off (the default) it is static; with them on it can displace to alternate positions and
  reorient to a flank, on notional triggers ([§20](docs/technical-reference.md#20-adaptive-plans-branches-sequels-and-battle-drills)).
  Blue has no reserve to commit, and no phase-line trigger binds in the demo scenario.
- The entity engine has no obstacles, breaching, smoke, drones, damage states or resupply. The
  brigade engine adds obstacles, breaching and C2 latency, but has no EW, no fixed-wing air and
  no air-defence units (SHORAD is a lethality factor, not a unit). See
  [§15](docs/technical-reference.md#15-known-limits-and-findings) and
  [§19.6](docs/technical-reference.md#196-limits-specific-to-the-brigade-level).
- Proficiency in the brigade engine is one number that slows four things in step and in
  proportion. Nothing says training degrades a brigade that evenly. It is there so that "less well
  trained" can reach more of a fight than hit chance, not as a measurement
  ([§19.10](docs/technical-reference.md#1910-strength-and-proficiency-att_proficiency-def_proficiency)).
- Every unit is checked against every enemy each tick, O(N_B × N_R); fine for a company team, not
  for a battalion.
- OSM multipolygon relations are ignored, so complex woods and courtyards rasterize incompletely.

**The statistics.**

- Intervals cover **Monte Carlo error only**. They do not cover model error, and they do not
  cover parameter uncertainty. In the predecessor lane-model notebook, parameter uncertainty
  accounted for about 96% of outcome variance against a ±0.02 Monte Carlo half-width; expect the
  same here. More replications do not touch that term — only calibration does.
  (Source: `notebooks/adversarial_combined_arms_mc.ipynb`; **not re-executed** — regenerate before
  quoting.)
- Rung 2's choice-model parameters (`lam_blue`, `lam_red`, `b_threat`) are **not identifiable**
  from aggregate outcomes. Identifying them needs choice-level data (who shot whom, when, with
  what alternatives available).
- Rungs 3 and 4 pin down only the breakpoints. Suppression, the fire-mission rate and the
  firing detection bonus barely move the outcomes of the current vignettes, so the match leaves
  them near their whole prior ranges.
- The brigade engine's rung-5 correction is right on average over six company fights but off by
  about ±0.15 in defender losses on any single terrain, and no pair of kill-rate multipliers
  fixes that ([§19.7](docs/technical-reference.md#197-rung-5-the-aggregation-correction-scriptsrung5_calibratepy)).
- The history-matching NROY box is axis-aligned. The ladder now carries the actual NROY vectors
  up and predicts from them, so correlations survive in the pool, but each wave still samples the
  box, which wastes points when the NROY set is thin and tilted.
- The NROY cutoff's 5% false-rejection rate holds only if each implausibility behaves like
  |N(0, 1)| at the truth. On synthetic truth the denominators are right on average (mean I² ≈ 1
  with no discrepancy term). Hit rates that rest on a handful of hits or misses break that, so
  they are left out of the match (the minimum-count screen); that brings rung 2 from 10% to
  about 7% (22/300) but throws away what those outputs say, and the last 2 points come from
  somewhere else, probably a few variances that run low. Against real data the discrepancy variance is a
  judgement, and the rate is only as good as that judgement.
- Brigade results rest on **20 replications per pairing** (`runs/brigade_table.json`). A rate
  near 0.5 then carries a Wilson interval about 0.40 wide, so the table separates 2:1 from 1:1
  and nothing finer. Raising it to 100 takes about an hour of CPU.

**Public release.** The adversary-nation force templates and command-and-control profiles in
`sim/nations.py` and `sim/c2.py` are invented for methodological demonstration and labelled as
such throughout. They are not intelligence products and carry no claim about any real army.

---

## Roadmap

**Verification, first.**

1. Define the plan distribution for a COA comparison in world coordinates (where the tanks may
   fire from, how Red may defend), so it does not change with the grid, and report comparisons
   over it. The cell-size study (above) shows the ranking turns on the plan, not on the
   line-of-sight method.
2. Bring rung 2's false rejection of the truth the rest of the way to 5% (now 22/300 with the
   minimum-count screen): check each output's variance at the truth and correct the ones that
   run low ([technical reference §8.7](docs/technical-reference.md#87-what-the-demo-run-showed)).
3. Add vignettes where suppression and indirect fires decide the fight, so rungs 3–4 can
   identify those parameters, and give the brigade engine a terrain-dependent exposure term so
   rung 5 matches case by case.
4. Commit a result artifact and manifest for every remaining quoted number (the C2 study).

**Validation: the first rung against real data.** Nothing here is validated, and the cheapest
credible first step is rung 1 against published probability-of-hit versus range curves for a
generic direct-fire weapon. Until a rung is fitted to something outside this repository, the
project is a methods demonstration.

**Complexity, deferred until the rungs are stable.** Smoke, drones, Red agency beyond displacing and reorienting (a counterattack, its own fires), a
Blue reserve to commit, damage states,
choice-level logging with a conditional-logit fitter for the target-choice parameters,
emulator-based implausibility in history matching, and battalion-scale range-gated engagement
lists. The full list is in
[technical reference §16](docs/technical-reference.md#16-roadmap).

---

## Documentation

- **[docs/technical-reference.md](docs/technical-reference.md)** — the full specification:
  repository layout, terrain, scenario, engine mechanics, parameters, statistics, the calibration
  ladder, sensitivity, reproducibility, scripts, apps, tests, limits, roadmap, references, and the
  brigade engine.
- **[docs/appendix-a-methodology.md](docs/appendix-a-methodology.md)** — derivations for every
  mechanic and estimator, keyed to the code.

## Attribution and licence

Code under the [Apache License 2.0](LICENSE). Map data © OpenStreetMap contributors (ODbL),
fetched through the Overpass API. Elevation from AWS Terrain Tiles (Terrarium), derived from open
sources including SRTM and ETOPO1.

Author: Jonathan Day. Personal research project; the views and the model are the author's own and
represent no organization. **Not for operational use.**
