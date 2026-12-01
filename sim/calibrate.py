"""History matching against reference outcomes, with stability and coverage diagnostics.

History matching (Craig, Goldstein, Seheult & Smith 1997; Vernon, Goldstein & Bower 2010) rules
out the parameter settings that cannot reproduce the reference outcomes, rather than searching
for a single best fit. For each candidate theta and each reference output z, the implausibility
is

    I(theta) = |E[f(theta)] - z| / sqrt(Var_mc(f) + Var_ref(z) + Var_disc)

where Var_mc is the simulator's Monte Carlo variance, Var_ref the reference's uncertainty, and
Var_disc the model-discrepancy variance you are willing to tolerate. Theta is "not ruled out yet"
(NROY) when its implausibilities pass a cutoff rule chosen so the true parameters are ruled out at
most alpha of the time however many outputs there are (see CUTOFF_RULES below; the old rule, max
I < 3, ruled out the truth about one time in six with 72 outputs). Waves re-sample inside the NROY
box until it stops shrinking. Up the ladder, each rung carries a pool of not-ruled-out vectors
rather than a single point, and a wave that rules out every candidate stops the climb.

Two reference sources are provided:
- SyntheticReference: the same engine run with hidden "true" parameters at high replication count.
  A stand-in for a higher-fidelity model; it lets the whole pipeline be exercised and tested offline.
- TableReference: a CSV/DataFrame of observed metrics with variances, keyed by terrain and vignette,
  for instrumented-training or higher-fidelity-model data.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import stats as sps
from scipy.stats import qmc

from .descriptors import DESCRIPTOR_NAMES
from .units import default_params
from .vignettes import (METRICS, RATIO_METRICS, apply_theta, metric_counts, metric_vars, metrics_of,
                        run_vignette)


# ---------------------------------------------------------------- reference sources
class SyntheticReference:
    """Reference outcomes from the engine itself at hidden parameter values."""

    def __init__(self, P_true, n=1500, seed=999, n_plans=3):
        self.P, self.n, self.seed, self.n_plans = P_true, n, seed, n_plans
        self._cache = {}

    def _run(self, terrain_key, terrain, vig):
        key = (terrain_key, vig)
        if key not in self._cache:
            res = run_vignette(terrain, vig, self.P, self.n, seed=self.seed, n_plans=self.n_plans)
            self._cache[key] = (metrics_of(res), metric_vars(res), metric_counts(res))
        return self._cache[key]

    def outcomes(self, terrain_key, terrain, vig):
        return self._run(terrain_key, terrain, vig)[:2]

    def counts(self, terrain_key, terrain, vig):
        """Mean numerator and denominator per replication of each ratio metric (see metric_counts)."""
        return self._run(terrain_key, terrain, vig)[2]


class TableReference:
    """Reference outcomes from a table with columns
    terrain_key, rung, armor, recon, fires, red_coa, <metric>, <metric>_var for each metric.
    Optional columns <metric>_num_per_rep and <metric>_den_per_rep (for the ratio metrics: e.g.
    hits and shots per engagement in the data) switch on the minimum-count screen for that
    metric; without them every ratio metric is used."""

    def __init__(self, df):
        self.df = df

    def _row(self, terrain_key, vig):
        d = self.df
        row = d[(d.terrain_key == terrain_key) & (d.rung == vig.rung) & (d.armor == vig.armor)
                & (d.recon == vig.recon) & (d.fires == vig.fires) & (d.red_coa == vig.red_coa)]
        return None if row.empty else row.iloc[0]

    def outcomes(self, terrain_key, terrain, vig):
        row = self._row(terrain_key, vig)
        if row is None:
            return None
        return ({m: float(row[m]) for m in METRICS if m in row},
                {m: float(row[f"{m}_var"]) for m in METRICS if f"{m}_var" in row})

    def counts(self, terrain_key, terrain, vig):
        row = self._row(terrain_key, vig)
        if row is None:
            return {}
        return {m: (float(row[f"{m}_num_per_rep"]), float(row[f"{m}_den_per_rep"])) for m in RATIO_METRICS
                if f"{m}_num_per_rep" in row and f"{m}_den_per_rep" in row}


# ---------------------------------------------------------------- history matching
# How a point is ruled out. Each output's implausibility I is, at the true parameters, roughly the
# absolute value of a standard normal (that is what the denominator is built to make it). With n
# outputs, "rule out if any I > 3" throws out the truth with probability about 1 - 0.9973^n when
# the outputs are independent: 18% for 72 outputs. Two rules that hold that error at alpha:
#   "bonferroni" (default): rule out if max I > max(3, z_{1 - alpha / (2n)}). The union bound makes
#       this hold however the outputs are correlated (the duel's p_win and blue_loss_frac are
#       identical, for example), at the cost of a slightly looser cut: 3.39 for n = 72 and
#       alpha = 0.05. It is never stricter than the per-output 3-sigma convention, so with fewer
#       than about 19 outputs it is the old rule.
#   "kth": rule out if the k-th largest I > 3 (Vernon, Goldstein & Bower 2010 use the second or
#       third largest), with k the smallest count such that P(at least k of n independent |Z| exceed
#       3) <= alpha. k = 2 for n = 72. Only correct if the outputs are close to independent.
#   "max3": the old rule (max I > 3), kept to reproduce earlier runs.
CUTOFF_RULES = ("bonferroni", "kth", "max3")


def implausibility_cutoff(n_out, rule="bonferroni", alpha=0.05, c=3.0):
    """Return (k, cutoff): a point is ruled out when its k-th largest implausibility exceeds cutoff."""
    if rule not in CUTOFF_RULES:
        raise ValueError(f"rule must be one of {CUTOFF_RULES}, got {rule!r}")
    if n_out < 1:
        return 1, float("inf")
    if rule == "max3":
        return 1, float(c)
    if rule == "bonferroni":
        return 1, float(max(c, sps.norm.isf(alpha / (2 * n_out))))
    p = 2 * sps.norm.sf(c)
    k = 1
    while k < n_out and sps.binom.sf(k - 1, n_out, p) > alpha:   # sf(k-1) = P(X >= k)
        k += 1
    return k, float(c)


def rule_statistic(I_values, rule="bonferroni", alpha=0.05, c=3.0):
    """Apply a cutoff rule to one point's implausibilities. Returns (statistic, cutoff, plausible)."""
    I = np.sort(np.asarray([v for v in I_values if np.isfinite(v)], float))[::-1]
    k, cut = implausibility_cutoff(len(I), rule, alpha, c)
    stat = float(I[k - 1]) if len(I) >= k else 0.0
    return stat, cut, bool(stat < cut)


class NoPlausibleParameters(RuntimeError):
    """Raised when a wave rules out every candidate. Against real data this is the main evidence
    that the model (not just its parameters) is wrong at this rung, so the climb stops here."""

    def __init__(self, rung, wave, n_points, min_stat, cutoff, worst_outputs):
        self.rung, self.wave, self.n_points = rung, wave, n_points
        self.min_stat, self.cutoff, self.worst_outputs = min_stat, cutoff, worst_outputs
        lines = "\n".join(f"    {o['terrain']} {o['vignette']} {o['metric']}: best I = {o['best_I']:.2f}"
                          for o in worst_outputs[:8])
        super().__init__(
            f"Rung {rung}, wave {wave}: all {n_points} candidates ruled out (smallest rule statistic "
            f"{min_stat:.2f} vs cutoff {cutoff:.2f}). The outputs no candidate can match:\n{lines}\n"
            "Check the reference data and the model's mechanics at this rung before widening priors "
            "or the discrepancy tolerance.")


@dataclass
class Wave:
    rung: int
    unit_box: np.ndarray          # (d, 2) box in unit coordinates sampled this wave
    thetas: np.ndarray            # (m, d) natural units
    implaus: np.ndarray           # (m,) max implausibility over outputs
    per_output: dict              # (terrain, vignette, metric) -> implausibility vector (m,)
    nroy: np.ndarray              # bool (m,)
    nroy_box: np.ndarray          # (d, 2) natural units, hull of NROY points
    n_reps: int
    stat: np.ndarray = None       # (m,) the rule statistic (k-th largest implausibility)
    cutoff: np.ndarray = None     # (m,) the cutoff it was compared with
    rule: str = "bonferroni"
    lower: np.ndarray = None      # (m, d_lower) lower-rung values each point was run with


@dataclass
class LadderState:
    """What the ladder carries upward.

    pool: (k, D) parameter vectors that were not ruled out at any rung climbed so far, one column
    per name in `names` (lower rungs first). Each row's lower-rung values were themselves drawn
    from the pool below, so the rows sample the joint not-ruled-out set, and their spread is the
    parameter uncertainty that later rungs and predictions should carry.
    P: the parameter dict at the pool row with the smallest rule statistic at the latest rung, a
    convenience point estimate that is itself not ruled out (the old box centre need not be).
    fixed: name -> (min, max) over the pool, for reporting.
    """
    P: dict
    waves: list = field(default_factory=list)
    fixed: dict = field(default_factory=dict)
    names: list = field(default_factory=list)
    pool: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))


def _box_sample(box, m, seed):
    d = box.shape[0]
    rng = np.random.default_rng(seed)
    u = qmc.LatinHypercube(d=d, seed=rng, optimization="random-cd" if m <= 300 else None).random(m)
    return box[:, 0] + u * (box[:, 1] - box[:, 0])


def _entropy(seed):
    return [int(s) for s in np.atleast_1d(seed)]


def _specs_named(names):
    from .vignettes import FREE
    by = {s.name: s for specs in FREE.values() for s in specs}
    return [by[n] for n in names]


def apply_named(P, names, values):
    """Copy of P with calibrated values written in by spec name."""
    return apply_theta(P, _specs_named(names), values) if len(names) else P


def _vig_label(vig):
    return f"{vig.armor}/R{int(vig.recon)}F{int(vig.fires)}/{vig.red_coa}"


# Minimum-count screen. A hit rate is a ratio of two counts (hits / shots), and its implausibility
# uses the delta-method variance, which assumes the ratio is close to normal. That fails when a
# run sees only a handful of hits or a handful of misses: at long range a section fires about 18
# shots per 300 replications and hits 2 or 3 of them, so the estimate is lumpy, skewed, and its
# estimated variance is itself very noisy (exactly 0 when every shot hits). Those outputs were most
# of the truth's false rejections at rung 2. The screen drops a ratio output from the match when a
# run of n_reps replications, at the reference's own rates, would expect fewer than min_count
# events in the numerator or (for hit rates) fewer than min_count misses: the usual "np >= 10 and
# n(1 - p) >= 10" rule for the normal approximation to a proportion. The set of outputs depends only
# on the reference and n_reps, so every candidate is scored on the same outputs.
MIN_COUNT = 10


def screened_out(counts, n_reps, min_count=MIN_COUNT):
    """Ratio metrics whose expected counts in a run of n_reps replications fall below min_count.
    counts: {metric: (numerator per rep, denominator per rep)}. Returns {metric: reason}."""
    out = {}
    if not min_count:
        return out
    for m, (num, den) in counts.items():
        if m not in RATIO_METRICS:
            continue
        e_num, e_den = n_reps * num, n_reps * den
        e_other = e_den - e_num if RATIO_METRICS[m] else e_den
        if e_num < min_count or e_other < min_count:
            what = "misses" if RATIO_METRICS[m] else "denominator events"
            out[m] = f"expects {e_num:.1f} events and {e_other:.1f} {what} in {n_reps} replications"
    return out


def _reference_outcomes(terrains, vignettes, reference, n_reps=None, min_count=MIN_COUNT, log=None):
    """Reference outcomes keyed by (terrain, vignette). With n_reps given, ratio outputs that fail
    the minimum-count screen are left out of the reference (and so out of the match)."""
    refs, dropped = {}, []
    for tk, t in terrains.items():
        for vig in vignettes:
            r = reference.outcomes(tk, t, vig)
            if r is None:
                continue
            z, zv = r
            if n_reps is not None and min_count and hasattr(reference, "counts"):
                drop = {m: why for m, why in screened_out(reference.counts(tk, t, vig), n_reps, min_count).items()
                        if m in z and np.isfinite(z[m])}     # outputs that would otherwise be matched
                if drop:
                    z = {m: v for m, v in z.items() if m not in drop}
                    dropped += [(tk, _vig_label(vig), m, why) for m, why in drop.items()]
            refs[tk, vig] = (z, zv)
    if not refs:
        raise ValueError("No reference outcomes match the vignettes at this rung.")
    if log and dropped:
        log(f"  minimum-count screen (at least {min_count} expected events each way in {n_reps} "
            f"replications) leaves out {len(dropped)} outputs: "
            + ", ".join(sorted({f"{m}" for _, _, m, _ in dropped})))
    return refs


# Parallel evaluation. Each candidate point already has its own seed, so running points in worker
# processes gives exactly the same numbers as running them one after another; n_jobs only changes
# the wall-clock time. The terrains and reference outcomes are handed to each worker once.
_WORKER = {}


def _worker_init(terrains, refs, n_reps, n_plans, disc_frac, disc_abs):
    _WORKER.update(terrains=terrains, refs=refs, n_reps=n_reps, n_plans=n_plans, disc_frac=disc_frac,
                   disc_abs=disc_abs)


def _resolve_refs(r, terrains, n_reps):
    """A point's own reference: outcomes as given, or a callable (the truth check's fresh synthetic
    reference) that builds them, so the expensive reference runs happen in the workers too."""
    return r(terrains, n_reps) if callable(r) else r


def _worker_eval(job):
    P, seed, refs = job
    w = _WORKER
    refs = _resolve_refs(refs, w["terrains"], w["n_reps"]) if refs is not None else w["refs"]
    return point_implausibilities(P, w["terrains"], refs, w["n_reps"], seed, w["n_plans"], w["disc_frac"],
                                  w["disc_abs"])


def evaluate_points(Ps, seeds, terrains, refs, n_reps, n_plans=3, disc_frac=0.05, disc_abs=0.02, n_jobs=1,
                    refs_each=None):
    """point_implausibilities for a list of parameter dicts, in n_jobs worker processes.
    refs_each: optional list of per-point reference outcomes, or callables (terrains, n_reps) -> outcomes
    (the truth check's fresh references)."""
    refs_each = refs_each or [None] * len(Ps)
    if n_jobs <= 1 or len(Ps) <= 1:
        return [point_implausibilities(P, terrains, _resolve_refs(r, terrains, n_reps) if r is not None else refs,
                                       n_reps, s, n_plans, disc_frac, disc_abs)
                for P, s, r in zip(Ps, seeds, refs_each)]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=n_jobs, initializer=_worker_init,
                             initargs=(terrains, refs, n_reps, n_plans, disc_frac, disc_abs)) as ex:
        return list(ex.map(_worker_eval, list(zip(Ps, seeds, refs_each))))


def point_implausibilities(P, terrains, refs, n_reps, seed, n_plans=3, disc_frac=0.05, disc_abs=0.02):
    """Implausibility of every reference output at one parameter dict P.

    disc_frac, disc_abs: model-discrepancy SD as disc_frac * |reference| + disc_abs (disc_abs is
    multiplied by 5 for minutes). Returns {(terrain, vignette, metric): I}."""
    out = {}
    for (tk, vig), (z, zv) in refs.items():
        res = run_vignette(terrains[tk], vig, P, n_reps, seed=seed, n_plans=n_plans)
        mu, mv = metrics_of(res), metric_vars(res)
        for met in METRICS:
            if met not in z or not np.isfinite(z[met]) or not np.isfinite(mu[met]):
                continue
            disc = (disc_frac * abs(z[met]) + (disc_abs if met != "minutes" else 5 * disc_abs)) ** 2
            out[tk, vig, met] = abs(mu[met] - z[met]) / np.sqrt(mv[met] + zv.get(met, 0.0) + disc)
    return out


def history_match(rung, specs, P_base, terrains, vignettes, reference, n_reps=300, m=60,
                  waves=3, threshold=3.0, disc_frac=0.05, seed=0, log=print, shrink_floor=0.05,
                  n_plans=3, rule="bonferroni", alpha=0.05, carry=None, disc_abs=0.02, min_count=MIN_COUNT,
                  n_jobs=1):
    """Run `waves` waves of history matching at one rung.

    terrains: dict terrain_key -> Terrain (training set). vignettes: list of Vignette at this rung.
    reference: object with .outcomes(terrain_key, terrain, vig) -> (metrics, variances) or None.
    rule, alpha, threshold: how a point is ruled out (see CUTOFF_RULES); threshold is the per-output
    cut used by "kth" and "max3".
    carry: None, or (names, values) with values (k, d_lower): lower-rung parameter vectors that
    were not ruled out. Each candidate is run with one row drawn at random, so lower-rung
    uncertainty is carried into this rung's test instead of being fixed at one point.
    seed: int or sequence of ints (SeedSequence entropy); every run gets its own seed.
    min_count: minimum-count screen for ratio outputs (see screened_out); 0 turns it off.
    n_jobs: worker processes for the candidates of a wave (same results as 1, faster).
    Raises NoPlausibleParameters if a wave rules out every candidate.
    Returns list of Wave.
    """
    d = len(specs)
    box = np.array([[0.0, 1.0]] * d)
    out = []
    ent = _entropy(seed)
    refs = _reference_outcomes(terrains, vignettes, reference, n_reps, min_count, log)
    lower_names, lower_vals = carry if carry is not None else ([], None)
    for w in range(waves):
        U = _box_sample(box, m, ent + [w, 0])
        thetas = np.array([[s.unit_to_value(u) for s, u in zip(specs, row)] for row in U])
        if lower_vals is not None and len(lower_vals):
            pick = np.random.default_rng(ent + [w, 1]).integers(len(lower_vals), size=m)
            lower = lower_vals[pick]
        else:
            lower = np.zeros((m, 0))
        per_output = {}
        implaus, stat, cutoff = np.zeros(m), np.zeros(m), np.zeros(m)
        nroy = np.zeros(m, bool)
        Ps = [apply_theta(apply_named(P_base, lower_names, lower[i]), specs, th) for i, th in enumerate(thetas)]
        all_Is = evaluate_points(Ps, [ent + [w, 2, i] for i in range(m)], terrains, refs, n_reps, n_plans,
                                 disc_frac, disc_abs, n_jobs)
        for i, Is in enumerate(all_Is):
            for key, I in Is.items():
                per_output.setdefault(key, np.full(m, np.nan))[i] = I
            implaus[i] = max(Is.values()) if Is else 0.0
            stat[i], cutoff[i], nroy[i] = rule_statistic(Is.values(), rule, alpha, threshold)
        if nroy.sum() == 0:
            worst = sorted(({"terrain": tk, "vignette": _vig_label(vig), "metric": met,
                             "best_I": float(np.nanmin(v))} for (tk, vig, met), v in per_output.items()),
                           key=lambda o: -o["best_I"])
            raise NoPlausibleParameters(rung, w + 1, m, float(stat.min()), float(np.median(cutoff)), worst)
        U_n = U[nroy]
        new_box = np.c_[U_n.min(0), U_n.max(0)]
        width = np.maximum(new_box[:, 1] - new_box[:, 0], shrink_floor)
        centre = new_box.mean(1)
        new_box = np.c_[np.clip(centre - width / 2, 0, 1), np.clip(centre + width / 2, 0, 1)]
        nroy_box = np.array([[s.unit_to_value(lo), s.unit_to_value(hi)] for s, (lo, hi) in zip(specs, new_box)])
        out.append(Wave(rung, box.copy(), thetas, implaus, per_output, nroy, nroy_box, n_reps,
                        stat=stat, cutoff=cutoff, rule=rule, lower=lower))
        log(f"  rung {rung} wave {w + 1}: {nroy.sum()}/{m} NROY ({rule}, cutoff {np.median(cutoff):.2f} "
            f"on the {'largest' if rule != 'kth' else 'k-th largest'} I), min statistic = {stat.min():.2f}, "
            f"box volume {np.prod(new_box[:, 1] - new_box[:, 0]):.3g}")
        box = new_box
    return out


def nroy_samples(wave, specs, k, seed=0):
    """Draw k parameter vectors uniformly from the last wave's NROY box (for prediction)."""
    rng = np.random.default_rng(seed)
    box = wave.nroy_box
    u = rng.random((k, len(specs)))
    return box[:, 0] + u * (box[:, 1] - box[:, 0])


def pool_from_waves(waves, lower_names, specs):
    """Joint not-ruled-out vectors from a rung's waves: every NROY point of every wave, with the
    lower-rung values it was run with. Returns (names, values (k, D), stats (k,))."""
    names = list(lower_names) + [s.name for s in specs]
    rows, stats = [], []
    for w in waves:
        for i in np.flatnonzero(w.nroy):
            rows.append(np.r_[w.lower[i], w.thetas[i]])
            stats.append(w.stat[i])
    return names, np.array(rows), np.array(stats)


def run_ladder(rungs, terrains, reference, lib_specs, *, n_reps=300, m=60, waves=3, seed=0,
               log=print, P0=None, half=1500.0, rule="bonferroni", alpha=0.05, n_plans=3,
               disc_frac=0.05, disc_abs=0.02, min_count=MIN_COUNT, start=None, n_jobs=1):
    """Climb the ladder. At each rung only that rung's parameters are free; each candidate is run
    with lower-rung values drawn from the pool of vectors not ruled out below, and the vectors not
    ruled out at this rung (with the lower values they used) become the pool for the next rung.
    Stops by raising NoPlausibleParameters if a rung rules out every candidate. Returns LadderState.
    start: a LadderState from rungs already climbed (load_state): the climb carries its pool up
    instead of starting from the defaults, so rungs 3 and 4 can be climbed on top of a saved rung 1-2
    run without redoing it. Its waves are kept in the returned state."""
    from .vignettes import FREE, rung_vignettes
    if start is not None:
        state = LadderState(P=start.P, waves=list(start.waves), fixed=dict(start.fixed), names=list(start.names),
                            pool=np.asarray(start.pool, float))
        P_base = P0 or default_params()
    else:
        state = LadderState(P=P0 or default_params())
        P_base = state.P
    for rung in rungs:
        specs = FREE[rung]
        carry = (state.names, state.pool) if state.names else None
        log(f"Rung {rung}: {len(specs)} free parameters, {len(terrains)} training terrains"
            + (f", {len(state.pool)} lower-rung vectors carried up" if carry else ""))
        ws = history_match(rung, specs, P_base, terrains, rung_vignettes(rung, half), reference,
                           n_reps=n_reps, m=m, waves=waves, seed=_entropy(seed) + [rung], log=log,
                           rule=rule, alpha=alpha, carry=carry, n_plans=n_plans, disc_frac=disc_frac,
                           disc_abs=disc_abs, min_count=min_count, n_jobs=n_jobs)
        state.waves.extend(ws)
        state.names, state.pool, stats = pool_from_waves(ws, state.names, specs)
        best = state.pool[int(np.argmin(stats))]
        state.P = apply_named(P_base, state.names, best)
        state.fixed = {n: (float(state.pool[:, j].min()), float(state.pool[:, j].max()))
                       for j, n in enumerate(state.names)}
        log(f"  {len(state.pool)} vectors not ruled out; best point: "
            + ", ".join(f"{n}={v:.3g}" for n, v in zip(state.names, best)))
    return state


# ---------------------------------------------------------------- diagnostics
@dataclass
class _FreshRef:
    """A fresh synthetic reference for one truth check, built where it is used (picklable)."""
    cls: type
    P: dict
    n: int
    seed: list
    n_plans: int
    vigs: list
    min_count: int

    def __call__(self, terrains, n_reps):
        ref = self.cls(self.P, n=self.n, seed=self.seed, n_plans=self.n_plans)
        return _reference_outcomes(terrains, self.vigs, ref, n_reps, self.min_count)


def truth_rejection(P_true, rung, terrains, reference, *, n_reps=300, k=20, seed=0, half=1500.0,
                    n_plans=3, disc_frac=0.05, disc_abs=0.02, alpha=0.05, rules=CUTOFF_RULES, log=print,
                    fresh_reference=False, min_count=MIN_COUNT, first=0, n_jobs=1):
    """Check the cutoff rule where the answer is known: evaluate the true parameters k times with
    independent Monte Carlo seeds against a synthetic reference, and count how often each rule
    would rule the truth out. A sound rule rules it out at most about alpha of the time.
    Also returns the mean of I^2 over all outputs, which should be about 1 if the implausibility
    denominators are right (below 1 when the discrepancy tolerance is doing work).

    With fresh_reference=False every check is scored against the same reference draw, so the
    rate is conditional on that draw: an output whose reference value happens to sit 2.5 of its
    own standard errors off is ruled out far more often than alpha, in every check. That is the
    situation of one real data set. With fresh_reference=True (SyntheticReference only) each
    check draws its own reference too, which measures the rule's marginal rate, the one alpha
    refers to.

    first: index of the first check (checks first .. first + k - 1), so a long check can be split
    across processes and the pieces added up; each check's seeds depend only on its index."""
    from .vignettes import rung_vignettes
    vigs = rung_vignettes(rung, half)
    refs = _reference_outcomes(terrains, vigs, reference, n_reps, min_count, log)
    out = dict(rung=rung, k=k, n_reps=n_reps, disc_frac=disc_frac, disc_abs=disc_abs, alpha=alpha,
               fresh_reference=bool(fresh_reference), min_count=min_count, first=first)
    I2, n_out, rej, over3 = [], 0, {r: 0 for r in rules}, {}
    idx = list(range(first, first + k))
    refs_each = None
    if fresh_reference:
        refs_each = [_FreshRef(type(reference), reference.P, reference.n,
                               [*np.atleast_1d(reference.seed).tolist(), 31, j], reference.n_plans, vigs, min_count)
                     for j in idx]
    all_Is = evaluate_points([P_true] * k, [_entropy(seed) + [rung, 9, j] for j in idx], terrains, refs, n_reps,
                             n_plans, disc_frac, disc_abs, n_jobs, refs_each)
    for Is in all_Is:
        vals = list(Is.values())
        n_out = len(vals)
        I2.extend(v * v for v in vals)
        for r in rules:
            rej[r] += not rule_statistic(vals, r, alpha)[2]
        for (tk, vig, met), v in Is.items():
            if v > 3:
                over3[met] = over3.get(met, 0) + 1
    out.update(n_outputs=n_out, mean_I2=float(np.mean(I2)), frac_over_3=float(np.mean(np.sqrt(I2) > 3)),
               rejected={r: rej[r] for r in rules}, rate={r: rej[r] / k for r in rules},
               over_3_by_metric=over3)
    log(f"  truth check, rung {rung}{' (fresh reference each check)' if fresh_reference else ''}: "
        f"{n_out} outputs, mean I^2 = {out['mean_I2']:.2f}; truth ruled out "
        + ", ".join(f"{r} {rej[r]}/{k}" for r in rules)
        + (f"; outputs over 3: {over3}" if over3 else ""))
    return out


def stability_report(waves):
    """Per parameter, how the NROY range moved across waves. Stable when the last two ranges
    overlap heavily and the width stopped shrinking."""
    rows = []
    by_rung = {}
    for w in waves:
        by_rung.setdefault(w.rung, []).append(w)
    for rung, ws in by_rung.items():
        d = ws[0].thetas.shape[1]
        for j in range(d):
            widths = [w.nroy_box[j, 1] - w.nroy_box[j, 0] for w in ws]
            centres = [w.nroy_box[j].mean() for w in ws]
            last, prev = ws[-1].nroy_box[j], ws[-2].nroy_box[j] if len(ws) > 1 else ws[-1].nroy_box[j]
            overlap = max(0.0, min(last[1], prev[1]) - max(last[0], prev[0])) / max(prev[1] - prev[0], 1e-12)
            rows.append(dict(rung=rung, param=j, width_first=widths[0], width_last=widths[-1],
                             shrink=widths[-1] / max(widths[0], 1e-12), centre_shift=centres[-1] - centres[0],
                             overlap_last_two=overlap, stable=bool(overlap > 0.7 and widths[-1] / max(widths[0], 1e-12) > 0.5)))
    return rows


def coverage_report(state, specs_by_rung, holdout, vignettes_by_rung, reference, n_reps=300,
                    k_theta=20, level=0.9, seed=0, log=print, min_count=MIN_COUNT):
    """On held-out terrains, predict each reference output with k_theta parameter vectors drawn
    from the ladder's pool (joint parameter uncertainty across every rung climbed) plus Monte
    Carlo noise, and report how often the central `level` prediction interval covers the
    reference. Target: coverage close to `level`. specs_by_rung is used only when the state has
    no pool (an old state file), in which case each rung's range is sampled uniformly."""
    rows = []
    rng = np.random.default_rng(seed)
    for rung, vigs in vignettes_by_rung.items():
        specs = specs_by_rung[rung]
        box = np.array([state.fixed[s.name] for s in specs])
        for tk, t in holdout.items():
            for vig in vigs:
                ref = reference.outcomes(tk, t, vig)
                if ref is None:
                    continue
                z, zv = ref
                if min_count and hasattr(reference, "counts"):
                    drop = screened_out(reference.counts(tk, t, vig), n_reps, min_count)
                    z = {m: v for m, v in z.items() if m not in drop}
                preds = {m: [] for m in METRICS}
                for j in range(k_theta):
                    if len(state.pool):
                        P_j = apply_named(state.P, state.names, state.pool[rng.integers(len(state.pool))])
                    else:
                        th = box[:, 0] + rng.random(len(specs)) * (box[:, 1] - box[:, 0])
                        P_j = apply_theta(state.P, specs, th)
                    res = run_vignette(t, vig, P_j, n_reps, seed=seed + j)
                    mu, mv = metrics_of(res), metric_vars(res)
                    for m in METRICS:
                        if np.isfinite(mu[m]):
                            preds[m].append(rng.normal(mu[m], np.sqrt(mv[m] + zv.get(m, 0.0))))
                for m in METRICS:
                    if m not in z or not np.isfinite(z[m]) or not preds[m] or not np.all(np.isfinite(preds[m])):
                        continue
                    lo, hi = np.quantile(preds[m], [(1 - level) / 2, 1 - (1 - level) / 2])
                    rows.append(dict(rung=rung, terrain=tk, vignette=f"{vig.armor}/R{int(vig.recon)}F{int(vig.fires)}/{vig.red_coa}",
                                     metric=m, ref=z[m], pred_lo=float(lo), pred_hi=float(hi),
                                     covered=bool(lo <= z[m] <= hi), error=float(np.mean(preds[m]) - z[m])))
    cov = np.mean([r["covered"] for r in rows]) if rows else np.nan
    log(f"Held-out coverage at {level:.0%}: {cov:.2f} over {len(rows)} outputs")
    return rows, float(cov)


def error_trend(rows, descriptors):
    """Regress prediction error on each terrain descriptor. A significant slope means the model's
    error depends on the kind of ground, which parameter tuning cannot fix: a mechanic is missing.
    rows: coverage_report rows; descriptors: terrain_key -> Descriptors."""
    out = []
    for m in METRICS:
        sub = [r for r in rows if r["metric"] == m]
        if len(sub) < 4:
            continue
        err = np.array([r["error"] for r in sub])
        if not np.all(np.isfinite(err)):
            continue
        for name in DESCRIPTOR_NAMES:
            x = np.array([getattr(descriptors[r["terrain"]], name) for r in sub])
            if x.std() == 0:
                continue
            res = sps.linregress(x, err)
            out.append(dict(metric=m, descriptor=name, slope=float(res.slope), p_value=float(res.pvalue),
                            flag=bool(res.pvalue < 0.05)))
    return out


def save_state(state, path):
    P = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in state.P.items()}
    json.dump(dict(P=P, fixed=state.fixed, names=list(state.names), pool=np.asarray(state.pool).tolist(),
                   waves=[dict(rung=w.rung, nroy_box=w.nroy_box.tolist(), n_nroy=int(w.nroy.sum()),
                               m=len(w.implaus), min_implaus=float(w.implaus.min()), n_reps=w.n_reps,
                               rule=w.rule, cutoff=None if w.cutoff is None else float(np.median(w.cutoff)),
                               min_stat=None if w.stat is None else float(w.stat.min()))
                          for w in state.waves]), open(path, "w"), indent=1)


def load_state(path):
    """Read a state.json written by save_state back into a LadderState, so a climb can continue
    from it (run_ladder(..., start=load_state(path))). Waves come back as summaries only: their
    rung and not-ruled-out box, enough for reporting, not their per-point implausibilities."""
    d = json.load(open(path))
    P = default_params()
    for k, v in d["P"].items():
        ref = P.get(k)
        P[k] = np.array(v, float) if isinstance(ref, np.ndarray) else tuple(v) if isinstance(ref, tuple) else v
    waves = [Wave(w["rung"], None, None, np.array([w["min_implaus"]]), {}, np.ones(w["n_nroy"], bool),
                  np.array(w["nroy_box"]), w["n_reps"], rule=w.get("rule", "bonferroni")) for w in d["waves"]]
    return LadderState(P=P, waves=waves, fixed={k: tuple(v) for k, v in d["fixed"].items()},
                       names=list(d["names"]), pool=np.array(d["pool"], float))
