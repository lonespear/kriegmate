"""Scenario geometry: Red positions, Blue start/SBF/OP positions, routes, and LOS tables."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .terrain import (BUILDING, CONCEAL, INF_COST, INF_SPEED, VEH_COST, VEH_SPEED, WATER,
                      los_fraction)
from .units import (BUILDING_FLOOR, COMPANY, DISMOUNT_HEIGHTS, EYE_DISMOUNT, EYE_RED, EYE_VEHICLE,
                    R_AT, RED_HEIGHTS, VEHICLE_HEIGHTS)


@dataclass(frozen=True)
class ScenarioConfig:
    bearing_deg: float = 90.0      # direction from the objective toward Blue's start (0 = north)
    start_dist: float = 1700.0
    sbf_min: float = 900.0
    sbf_max: float = 1400.0
    op_min: float = 1000.0
    op_max: float = 1500.0
    dismount_dist: float = 450.0
    red_radius: float = 300.0
    danger_close: float = 250.0
    max_minutes: float = 60.0


def _grid_graph(cost, cell):
    n = cost.shape[0]
    idx = np.arange(n * n).reshape(n, n)
    flat = cost.ravel()
    I, J = np.mgrid[0:n, 0:n]
    rows, cols, w = [], [], []
    for di, dj in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        I2, J2 = I + di, J + dj
        ok = (I2 >= 0) & (I2 < n) & (J2 >= 0) & (J2 < n)
        a, b = idx[I[ok], J[ok]], idx[I2[ok], J2[ok]]
        c = 0.5 * (flat[a] + flat[b]) * cell * np.hypot(di, dj)
        fin = np.isfinite(c)
        rows += [a[fin], b[fin]]
        cols += [b[fin], a[fin]]
        w += [c[fin], c[fin]]
    return coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n * n, n * n)).tocsr()


def _bearing(x, y):
    return np.degrees(np.arctan2(x, y)) % 360


def _ang_diff(a, b):
    return np.abs((np.asarray(a) - b + 180) % 360 - 180)


def _greedy(scores, xy, k, spacing, exclude=(), rng=None, temperature=0.0):
    """Pick k well-spaced cells in score order. With temperature > 0, scores get Gumbel noise
    scaled by temperature, so repeated calls sample different good positions (a logit over cells)."""
    if k <= 0:
        return []
    if temperature > 0 and rng is not None:
        scores = scores + temperature * rng.gumbel(size=len(scores))
    # Many cells tie on score (equal visibility fractions). NumPy's default sort orders ties
    # differently on CPUs with and without AVX-512, which moved SBF/OP placement and the
    # headline result between machines. Round away last-digit noise, then sort stably so ties
    # always break by candidate order, which the seeded rng fixes.
    order = np.argsort(-np.round(scores, 9), kind="stable")
    picks = [np.asarray(e) for e in exclude]
    chosen = []
    for o in order:
        if all(np.hypot(*(xy[o] - p)) >= spacing for p in picks):
            chosen.append(o)
            picks.append(xy[o])
            if len(chosen) == k:
                break
    return chosen


# Adaptive plans (notional): where the company commander decides whether to keep the planned
# assault or switch the mounted infantry to the flank, and how far off the objective's flank the
# alternate dismount point lies.
FLANK_DECISION_M = 900.0
FLANK_OFFSET_M = 450.0


class Scenario:
    """Places both forces on the ground, routes Blue, and precomputes LOS along every route.

    seed drives the candidate-cell sampling. placement_temperature > 0 makes Red, SBF and OP
    placement stochastic (a logit over scored cells); route_noise > 0 perturbs the movement
    cost grids with a lognormal random field so routes vary between seeds. Both default to 0 for
    the deterministic, best-scored plan; the outer-loop tools sample them.
    """

    def __init__(self, terrain, cfg: ScenarioConfig, roster=COMPANY, seed=0, placement_temperature=0.0,
                 route_noise=0.0):
        self.t, self.cfg, self.R = terrain, cfg, roster
        self.seed, self.route_noise = seed, float(route_noise)
        self.rng = np.random.default_rng(seed)
        self.temperature = float(placement_temperature)
        t = terrain
        if cfg.start_dist > t.half - t.cell:
            raise ValueError(f"Start distance {cfg.start_dist:.0f} m is outside the {2 * t.half:.0f} m area. "
                             "Shorten it or load a larger area.")
        self.vcost, self.icost = VEH_COST[t.cls].copy(), INF_COST[t.cls].copy()
        if route_noise > 0:
            from scipy.ndimage import gaussian_filter
            field = gaussian_filter(self.rng.normal(size=t.cls.shape), sigma=3)
            field = np.exp(route_noise * field / field.std())
            self.vcost, self.icost = self.vcost * field, self.icost * field
        self.Gv, self.Gi = _grid_graph(self.vcost, t.cell), _grid_graph(self.icost, t.cell)
        self.cx, self.cy = (a.ravel() for a in t.cell_centres())
        self.dir = np.array([np.sin(np.radians(cfg.bearing_deg)), np.cos(np.radians(cfg.bearing_deg))])
        self.obj_i = self._snap(0.0, 0.0, self.icost)
        self.obj_v = self._snap(0.0, 0.0, self.vcost)
        self.dv, self.pv = dijkstra(self.Gv, indices=self.obj_v, return_predecessors=True)
        self.di, self.pi = dijkstra(self.Gi, indices=self.obj_i, return_predecessors=True)
        self._place_red()
        self._place_blue_starts()
        self._place_sbf_op()
        self._unit_cache = {}
        self._tables = {}

    # ---------------------------------------------------------------- placement
    def _snap(self, x, y, cost, reach=None):
        ok = np.isfinite(cost.ravel())
        if reach is not None:
            ok &= np.isfinite(reach)
        if not ok.any():
            raise ValueError("No passable ground in the area.")
        d = np.where(ok, np.hypot(self.cx - x, self.cy - y), np.inf)
        return int(np.argmin(d))

    def _xy(self, node):
        return np.array([self.cx[node], self.cy[node]])

    def _sample(self, mask, k):
        idx = np.flatnonzero(mask)
        if len(idx) > k:
            idx = self.rng.choice(idx, k, replace=False)
        return idx

    def _place_red(self):
        t, cfg = self.t, self.cfg
        r = np.hypot(self.cx, self.cy)
        cls = t.cls.ravel()
        building = (cls == BUILDING)
        conceal = CONCEAL[cls]

        def score(cands, dists, spread, heights):
            pts = np.array([d * np.array([np.sin(np.radians(cfg.bearing_deg + a)),
                                          np.cos(np.radians(cfg.bearing_deg + a))])
                            for d in dists for a in spread])
            P, Q = len(cands), len(pts)
            obs = np.repeat(np.c_[self.cx[cands], self.cy[cands]], Q, 0)
            eye = np.repeat(EYE_RED + BUILDING_FLOOR * building[cands], Q)
            vis = los_fraction(t, obs, eye, np.tile(pts, (P, 1)), heights).reshape(P, Q).mean(1)
            return vis

        at_c = self._sample((r <= cfg.red_radius) & (cls != WATER), 250)
        at_s = score(at_c, np.linspace(600, cfg.start_dist, 8), [-25, -12, 0, 12, 25], VEHICLE_HEIGHTS)
        at_s = at_s + 0.4 * (1 - conceal[at_c])
        xy = np.c_[self.cx[at_c], self.cy[at_c]]
        n_at = int((self.R.rtype == R_AT).sum())
        n_inf = self.R.nr - n_at
        at = [at_c[k] for k in _greedy(at_s, xy, n_at, 60, rng=self.rng, temperature=self.temperature)]
        inf_c = self._sample((r <= min(cfg.red_radius, 180)) & (cls != WATER), 250)
        inf_s = score(inf_c, np.linspace(150, 800, 6), [-25, -12, 0, 12, 25], DISMOUNT_HEIGHTS)
        inf_s = inf_s + 0.6 * (1 - conceal[inf_c])
        xy2 = np.c_[self.cx[inf_c], self.cy[inf_c]]
        inf = [inf_c[k] for k in _greedy(inf_s, xy2, n_inf, 40, exclude=[self._xy(a) for a in at],
                                         rng=self.rng, temperature=self.temperature)]
        nodes = at + inf
        if len(nodes) < self.R.nr:
            raise ValueError("Not enough dry ground near the objective to place the defense.")
        self.red_nodes = np.array(nodes)
        self.rpos = np.c_[self.cx[self.red_nodes], self.cy[self.red_nodes]]
        self.r_building = building[self.red_nodes]
        self.r_conceal = conceal[self.red_nodes]
        self.r_eye = EYE_RED + BUILDING_FLOOR * self.r_building
        self.r_heights = RED_HEIGHTS[None, :] + BUILDING_FLOOR * self.r_building[:, None]

    def _place_blue_starts(self):
        cfg = self.cfg
        c = cfg.start_dist * self.dir
        perp = np.array([self.dir[1], -self.dir[0]])
        offsets = self.R.start_offsets()
        self.start_nodes = []
        for u, off in enumerate(offsets):
            p = c + off * perp
            if self.R.is_scout[u]:
                self.start_nodes.append(self._snap(*p, self.icost, reach=self.di))
            else:
                self.start_nodes.append(self._snap(*p, self.vcost, reach=self.dv))

    def _place_sbf_op(self):
        t, cfg = self.t, self.cfg
        r = np.hypot(self.cx, self.cy)
        ang = _ang_diff(_bearing(self.cx, self.cy), cfg.bearing_deg)
        conceal = CONCEAL[t.cls.ravel()]

        def pick(mask, eye, k, spacing, w_conceal, label):
            cands = self._sample(mask, 300)
            if len(cands) < k:
                raise ValueError(f"No usable {label} positions; widen the {label} ring or change the bearing.")
            P, NR = len(cands), self.R.nr
            obs = np.repeat(np.c_[self.cx[cands], self.cy[cands]], NR, 0)
            tgt = np.tile(self.rpos, (P, 1))
            vis = los_fraction(t, obs, eye, tgt, np.tile(self.r_heights, (P, 1))).reshape(P, NR).mean(1)
            s = vis + w_conceal * (1 - conceal[cands])
            xy = np.c_[self.cx[cands], self.cy[cands]]
            return ([cands[i] for i in _greedy(s, xy, k, spacing, rng=self.rng, temperature=self.temperature)],
                    float(vis.max()))

        sbf_mask = (r >= cfg.sbf_min) & (r <= cfg.sbf_max) & (ang <= 45) & np.isfinite(self.dv)
        n_sbf = max(1, int(self.R.is_tank.sum()))
        self.sbf_nodes, self.sbf_best_vis = pick(sbf_mask, EYE_VEHICLE, n_sbf, 60, 0.2, "support-by-fire")
        n_op = int(self.R.is_scout.sum())
        if n_op:
            op_mask = (r >= cfg.op_min) & (r <= cfg.op_max) & (ang <= 60) & np.isfinite(self.di)
            self.op_nodes, _ = pick(op_mask, EYE_DISMOUNT, n_op, 150, 0.5, "observation post")
        else:
            self.op_nodes = []

    # ---------------------------------------------------------------- routes
    @staticmethod
    def _path(u, pred, src):
        cells = [u]
        while u != src:
            u = pred[u]
            if u < 0:
                raise ValueError("A unit has no route to its destination. Change the bearing or start distance.")
            cells.append(u)
        return cells

    def _route(self, u, armor):
        s = self.start_nodes[u]
        R = self.R
        if R.is_tank[u]:
            if armor == "SBF":
                dst = self.sbf_nodes[int(R.is_tank[:u].sum()) % len(self.sbf_nodes)]
                _, pred = dijkstra(self.Gv, indices=dst, return_predecessors=True)
                return self._path(s, pred, dst), None
            return self._path(s, self.pv, self.obj_v), None
        if R.is_scout[u]:
            dst = self.op_nodes[int(R.is_scout[:u].sum()) % len(self.op_nodes)]
            _, pred = dijkstra(self.Gi, indices=dst, return_predecessors=True)
            return self._path(s, pred, dst), 0
        veh = self._path(s, self.pv, self.obj_v)
        cut = next((k for k, c in enumerate(veh)
                    if np.hypot(self.cx[c], self.cy[c]) <= self.cfg.dismount_dist), len(veh) - 1)
        foot = self._path(veh[cut], self.pi, self.obj_i)
        return veh[:cut + 1] + foot[1:], cut + 1

    def _unit(self, u, armor):
        key = (u, armor if self.R.is_tank[u] else None)
        if key in self._unit_cache:
            return self._unit_cache[key]
        t, NR = self.t, self.R.nr
        cells, dis_k = self._route(u, armor)
        K = len(cells)
        xy = np.c_[self.cx[cells], self.cy[cells]]
        seg = np.r_[0.0, np.hypot(*np.diff(xy, axis=0).T)]
        cum = np.cumsum(seg)
        vehicle = np.ones(K, bool) if dis_k is None else (np.arange(K) < dis_k)
        cls = t.cls.ravel()[cells]
        speed = np.where(vehicle, VEH_SPEED[cls], INF_SPEED[cls])
        obs = np.repeat(xy, NR, 0)
        red = np.tile(self.rpos, (K, 1))
        eye = np.repeat(np.where(vehicle, EYE_VEHICLE, EYE_DISMOUNT), NR)
        visR = los_fraction(t, obs, eye, red, np.tile(self.r_heights, (K, 1))).reshape(K, NR)
        hts = np.where(vehicle[:, None], VEHICLE_HEIGHTS, DISMOUNT_HEIGHTS)
        visB = los_fraction(t, red, np.tile(self.r_eye, K), obs, np.repeat(hts, NR, 0)).reshape(K, NR)
        dist = np.hypot(obs[:, 0] - red[:, 0], obs[:, 1] - red[:, 1]).reshape(K, NR)
        rec = dict(xy=xy, cum=cum, vehicle=vehicle, speed=speed, conceal=CONCEAL[cls],
                   visR=visR, visB=visB, dist=dist, K=K)
        self._unit_cache[key] = rec
        return rec

    def tables(self, armor):
        """Padded per-unit route tables for the engine (shapes (NB, K, ...))."""
        if armor in self._tables:
            return self._tables[armor]
        recs = [self._unit(u, armor) for u in range(self.R.nb)]
        K = max(r["K"] for r in recs)

        def pad(key):
            out = []
            for r in recs:
                a = r[key]
                reps = K - len(a)
                if reps:
                    a = np.concatenate([a, np.repeat(a[-1:], reps, 0)])
                out.append(a)
            return np.stack(out)

        cum = pad("cum")
        for u, r in enumerate(recs):                    # keep padded distances strictly increasing
            cum[u, r["K"]:] = r["cum"][-1] + 1e-3 * np.arange(1, K - r["K"] + 1)
        tab = dict(xy=pad("xy"), cum=cum, length=np.array([r["cum"][-1] for r in recs]),
                   vehicle=pad("vehicle"), speed_fac=pad("speed"), conceal=pad("conceal"),
                   visR=pad("visR"), visB=pad("visB"), dist=pad("dist"),
                   rpos=self.rpos, r_conceal=self.r_conceal, cfg=self.cfg, roster=self.R)
        self._tables[armor] = tab
        return tab

    def adaptive_tables(self, armor):
        """The planned tables plus the alternates (key "alt") that the adaptive engine needs."""
        tab = dict(self.tables(armor))
        tab["alt"] = self.alt_tables(armor)
        return tab

    # ---------------------------------------------------------------- alternates (adaptive plans)
    def _alternates(self):
        """Positions the adaptive plans can switch to, computed once and only when asked for.

        - flank_node: the assault's alternate approach, a covered point off the objective's flank
          (FM 3-0 envelopment at company level; ATP 3-21.8 assault from an unexpected direction).
        - red_alt: each Red AT team's alternate fighting position and each Red infantry team's
          supplementary position oriented on that flank (ATP 3-21.8 defense: primary, alternate
          and supplementary positions).
        - alt_sbf: an alternate support-by-fire position per tank, at least 150 m from the planned
          one, scored against both the primary and the alternate Red positions.

        A separate random stream is used, so asking for alternates never moves the primary plan.
        """
        if getattr(self, "_alt", None) is not None:
            return self._alt
        t, cfg = self.t, self.cfg
        rng = np.random.default_rng([int(self.seed), 7])

        def sample(mask, k):
            idx = np.flatnonzero(mask)
            return rng.choice(idx, k, replace=False) if len(idx) > k else idx

        r = np.hypot(self.cx, self.cy)
        cls = t.cls.ravel()
        building = cls == BUILDING
        conceal = CONCEAL[cls]
        perp = np.array([self.dir[1], -self.dir[0]])

        # the flank: a mounted approach to a dismount point off the objective's flank, on the side
        # Red's primary positions see least of
        best = None
        for sign in (1.0, -1.0):
            node = self._snap(*(sign * FLANK_OFFSET_M * perp), self.vcost, reach=self.dv)
            p = self._xy(node)
            vis = los_fraction(t, self.rpos, self.r_eye, np.repeat(p[None], self.R.nr, 0),
                               np.tile(VEHICLE_HEIGHTS, (self.R.nr, 1))).mean()
            if best is None or vis < best[0]:
                best = (vis, node, sign)
        _, self.flank_node, self.flank_sign = best
        flank_xy = self._xy(self.flank_node)
        dec = np.array([FLANK_DECISION_M * self.dir])
        flank_pts = np.r_[dec + (flank_xy - dec) * np.linspace(0.25, 1.0, 4)[:, None],
                          flank_xy * np.linspace(0.6, 0.2, 3)[:, None]]

        def score_red(cands, pts, heights):
            Pn, Q = len(cands), len(pts)
            obs = np.repeat(np.c_[self.cx[cands], self.cy[cands]], Q, 0)
            eye = np.repeat(EYE_RED + BUILDING_FLOOR * building[cands], Q)
            return los_fraction(t, obs, eye, np.tile(pts, (Pn, 1)), heights).reshape(Pn, Q).mean(1)

        # Red AT alternates: same frontal job, a different spot
        n_at = int((self.R.rtype == R_AT).sum())
        prim = [self._xy(nd) for nd in self.red_nodes]
        alt = list(self.red_nodes)
        if n_at:
            at_c = sample((r <= cfg.red_radius) & (cls != WATER), 250)
            front = np.array([d * np.array([np.sin(np.radians(cfg.bearing_deg + a)),
                                            np.cos(np.radians(cfg.bearing_deg + a))])
                              for d in np.linspace(600, cfg.start_dist, 8) for a in [-25, -12, 0, 12, 25]])
            s_at = score_red(at_c, front, VEHICLE_HEIGHTS) + 0.4 * (1 - conceal[at_c])
            picks = _greedy(s_at, np.c_[self.cx[at_c], self.cy[at_c]], n_at, 60, exclude=prim)
            for q, k in enumerate(picks):
                alt[q] = at_c[k]
        # Red infantry supplementary positions: oriented on the flank approach
        n_inf = self.R.nr - n_at
        if n_inf:
            inf_c = sample((r <= min(cfg.red_radius, 180)) & (cls != WATER), 250)
            s_inf = score_red(inf_c, flank_pts, DISMOUNT_HEIGHTS) + 0.6 * (1 - conceal[inf_c])
            ex = prim + [self._xy(a) for a in alt[:n_at]]
            picks = _greedy(s_inf, np.c_[self.cx[inf_c], self.cy[inf_c]], n_inf, 40, exclude=ex)
            for q, k in enumerate(picks):
                alt[n_at + q] = inf_c[k]
        alt = np.array(alt)
        rb = building[alt]
        red_alt = dict(nodes=alt, rpos=np.c_[self.cx[alt], self.cy[alt]], conceal=conceal[alt],
                       eye=EYE_RED + BUILDING_FLOOR * rb, heights=RED_HEIGHTS[None, :] + BUILDING_FLOOR * rb[:, None])

        # alternate SBF positions, >= 150 m from every planned one
        alt_sbf = []
        n_sbf = len(self.sbf_nodes)
        if n_sbf:
            ang = _ang_diff(_bearing(self.cx, self.cy), cfg.bearing_deg)
            planned = np.array([self._xy(nd) for nd in self.sbf_nodes])
            far = np.min(np.hypot(self.cx[:, None] - planned[None, :, 0], self.cy[:, None] - planned[None, :, 1]), 1) >= 150.0
            mask = (r >= cfg.sbf_min) & (r <= cfg.sbf_max) & (ang <= 60) & np.isfinite(self.dv) & far
            cands = sample(mask, 300)
            if len(cands) >= n_sbf:
                tgts = np.r_[self.rpos, red_alt["rpos"]]
                hts = np.r_[self.r_heights, red_alt["heights"]]
                Pn, Q = len(cands), len(tgts)
                obs = np.repeat(np.c_[self.cx[cands], self.cy[cands]], Q, 0)
                vis = los_fraction(t, obs, EYE_VEHICLE, np.tile(tgts, (Pn, 1)), np.tile(hts, (Pn, 1))).reshape(Pn, Q).mean(1)
                sc = vis + 0.2 * (1 - conceal[cands])
                alt_sbf = [cands[i] for i in _greedy(sc, np.c_[self.cx[cands], self.cy[cands]], n_sbf, 60)]
        self._alt = dict(flank_node=self.flank_node, flank_sign=self.flank_sign, red=red_alt, sbf=alt_sbf)
        return self._alt

    def _alt_route(self, u, armor):
        """(cells, dismount index, branch arc length) for unit u's alternate route. The alternate
        shares the planned route's cells up to the branch point, so a unit can switch while it is
        still on the shared part without jumping."""
        A = self._alternates()
        R = self.R
        cells0, dis0 = self._route(u, armor)
        rec0 = self._unit(u, armor)
        if R.is_tank[u] and armor == "SBF" and A["sbf"]:
            dst = A["sbf"][int(R.is_tank[:u].sum()) % len(A["sbf"])]
            _, pred = dijkstra(self.Gv, indices=dst, return_predecessors=True)
            ext = self._path(cells0[-1], pred, dst)
            return cells0 + ext[1:], dis0, float(rec0["cum"][-1])
        if R.is_inf[u]:
            # branch at the first mounted cell within FLANK_DECISION_M of the objective; the
            # carriers take the infantry to the flank dismount point, and the assault goes in on foot
            veh = cells0[:dis0]
            b = next((k for k, c in enumerate(veh) if np.hypot(self.cx[c], self.cy[c]) <= FLANK_DECISION_M), 0)
            _, pred = dijkstra(self.Gv, indices=A["flank_node"], return_predecessors=True)
            to_flank = self._path(veh[b], pred, A["flank_node"])
            to_obj = self._path(A["flank_node"], self.pi, self.obj_i)
            cells = veh[:b + 1] + to_flank[1:]
            return cells + to_obj[1:], len(cells), float(rec0["cum"][b])
        return cells0, dis0, float(rec0["cum"][-1])

    def _los_rec(self, cells, dis_k, red):
        """visR, visB, dist from route cells to one set of Red positions."""
        t, NR = self.t, self.R.nr
        K = len(cells)
        xy = np.c_[self.cx[cells], self.cy[cells]]
        vehicle = np.ones(K, bool) if dis_k is None else (np.arange(K) < dis_k)
        obs = np.repeat(xy, NR, 0)
        tgt = np.tile(red["rpos"], (K, 1))
        eye = np.repeat(np.where(vehicle, EYE_VEHICLE, EYE_DISMOUNT), NR)
        visR = los_fraction(t, obs, eye, tgt, np.tile(red["heights"], (K, 1))).reshape(K, NR)
        hts = np.where(vehicle[:, None], VEHICLE_HEIGHTS, DISMOUNT_HEIGHTS)
        visB = los_fraction(t, tgt, np.tile(red["eye"], K), obs, np.repeat(hts, NR, 0)).reshape(K, NR)
        dist = np.hypot(obs[:, 0] - tgt[:, 0], obs[:, 1] - tgt[:, 1]).reshape(K, NR)
        return visR, visB, dist

    def alt_tables(self, armor):
        """Route tables with a route-variant axis V (0 planned, 1 alternate) and a Red-position
        axis W (0 primary, 1 alternate/supplementary), for the adaptive engine.

        Shapes: xy (V, NB, K, 2); cum, vehicle, speed_fac, conceal (V, NB, K); length (V, NB);
        visR, visB, dist (V, NB, K, NR, W); branch_s (NB,); rpos (W, NR, 2); r_conceal (W, NR).
        Variant 0 against the primary Red positions is the planned table, value for value, so an
        adaptive run in which nothing triggers reproduces the planned run exactly.
        """
        key = ("alt", armor)
        if key in self._tables:
            return self._tables[key]
        A = self._alternates()
        t, NB, NR = self.t, self.R.nb, self.R.nr
        red0 = dict(rpos=self.rpos, eye=self.r_eye, heights=self.r_heights)
        red1 = A["red"]
        cls = t.cls.ravel()
        recs = [[None] * NB, [None] * NB]
        branch = np.zeros(NB)
        for u in range(NB):
            r0 = self._unit(u, armor)
            cells0, dis0 = self._route(u, armor)
            v1, vb1, w1 = self._los_rec(cells0, dis0, red1)
            recs[0][u] = dict(xy=r0["xy"], cum=r0["cum"], vehicle=r0["vehicle"], speed=r0["speed"],
                              conceal=r0["conceal"], visR=np.stack([r0["visR"], v1], -1),
                              visB=np.stack([r0["visB"], vb1], -1), dist=np.stack([r0["dist"], w1], -1),
                              K=r0["K"])
            cells, dis_k, b = self._alt_route(u, armor)
            branch[u] = b
            if len(cells) == len(cells0):
                recs[1][u] = recs[0][u]
                continue
            K = len(cells)
            xy = np.c_[self.cx[cells], self.cy[cells]]
            cum = np.cumsum(np.r_[0.0, np.hypot(*np.diff(xy, axis=0).T)])
            vehicle = np.ones(K, bool) if dis_k is None else (np.arange(K) < dis_k)
            c = cls[cells]
            speed = np.where(vehicle, VEH_SPEED[c], INF_SPEED[c])
            a0, b0, d0 = self._los_rec(cells, dis_k, red0)
            a1, b1, d1 = self._los_rec(cells, dis_k, red1)
            visR, visB, dist = np.stack([a0, a1], -1), np.stack([b0, b1], -1), np.stack([d0, d1], -1)
            m = int(np.searchsorted(cum, b, side="right"))     # cells on the shared prefix
            pre = recs[0][u]
            for arr, src in ((visR, pre["visR"]), (visB, pre["visB"]), (dist, pre["dist"])):
                arr[:m] = src[:m]                              # identical values while still on the shared part
            cum[:m] = pre["cum"][:m]
            recs[1][u] = dict(xy=xy, cum=cum, vehicle=vehicle, speed=speed, conceal=CONCEAL[c],
                              visR=visR, visB=visB, dist=dist, K=K)
        K = max(r["K"] for v in recs for r in v)

        def pad(v, key):
            out = []
            for r in recs[v]:
                a = r[key]
                reps = K - len(a)
                if reps:
                    a = np.concatenate([a, np.repeat(a[-1:], reps, 0)])
                out.append(a)
            return np.stack(out)

        tab = {}
        for key2 in ("xy", "vehicle", "speed", "conceal", "visR", "visB", "dist"):
            tab[key2] = np.stack([pad(0, key2), pad(1, key2)])
        cum = np.stack([pad(0, "cum"), pad(1, "cum")])
        for v in range(2):
            for u, r in enumerate(recs[v]):
                cum[v, u, r["K"]:] = r["cum"][-1] + 1e-3 * np.arange(1, K - r["K"] + 1)
        tab["cum"] = cum
        tab["speed_fac"] = tab.pop("speed")
        tab["length"] = np.array([[r["cum"][-1] for r in recs[v]] for v in range(2)])
        tab["branch_s"] = branch
        tab["rpos"] = np.stack([self.rpos, red1["rpos"]])
        tab["r_conceal"] = np.stack([self.r_conceal, red1["conceal"]])
        tab["flank_xy"] = self._xy(A["flank_node"])
        tab["alt_sbf_xy"] = np.array([self._xy(nd) for nd in A["sbf"]]).reshape(-1, 2)
        self._tables[key] = tab
        return tab

    def routes_xy(self, armor):
        return [self._unit(u, armor)["xy"] for u in range(self.R.nb)]

    def dismount_points(self):
        out = []
        for u in np.flatnonzero(self.R.is_inf):
            rec = self._unit(u, "SBF")
            k = int(np.argmin(rec["vehicle"])) if not rec["vehicle"].all() else rec["K"] - 1
            out.append(rec["xy"][k])
        return np.array(out).reshape(-1, 2)


__all__ = ["Scenario", "ScenarioConfig"]
