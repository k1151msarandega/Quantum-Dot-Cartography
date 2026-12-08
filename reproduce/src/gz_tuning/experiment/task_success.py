# src/gz_tuning/experiment/task_success.py
"""
Plug-in task-success metric: "if we had to stop now and act on the belief, would we reach the target occupation?"

Placement in the repo: src/gz_tuning/experiment/task_success.py   (no dependency on the filter's internals except
`pf.particles[i].kalman.params`, `.weight`; it only reads the belief).

Definitions
-----------
  belief          weighted particle set {(w_i, theta_i)}  (per-particle Gaussian widths are NOT used: this is the
                  plug-in rule, a deliberately simple decision layer; the full-posterior version is a later step)
  P_i(target|v)   Boltzmann probability of the target occupation under particle i at gate voltages v,
                  over the 2^4 states bracketing the continuous prediction  a = Cgd_i v  plus the target itself
  v*              argmax_v  sum_i w_i P_i(target | v)     (multi-start: each particle's own target-region centre,
                  the weighted mean of those, then a shrinking-radius random local search)
  success         ground state of the TRUE device at v* equals the target  (zero-temperature, QArray's ground_state_open)
  distance        in V_add units (one electron added = 1 along every virtual-gate axis, i.e. u = Cgd v):
                  d_region = Euclid. distance from u(v*) to the TRUE target polytope (0 if inside),
                  d_centre = distance from u(v*) to the polytope's Chebyshev centre.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import linprog, minimize

from qarray_env import DeviceParams, QArrayEnv

KB = 8.617333262145e-5
TARGET = np.array([1.0, 1.0, 1.0, 1.0])


class DeviceGeometry:
    """Cgd, Cdd^-1 of one device (one particle or the truth) and its target polytope in u = Cgd v coordinates."""

    def __init__(self, params: DeviceParams, vg_max: float):
        env = QArrayEnv(params)
        self.env = env
        self.cgd = np.asarray(env._model.cgd, dtype=np.float64)
        self.cinv = np.asarray(env._model.cdd_inv, dtype=np.float64)
        self.cgd_inv = np.linalg.inv(self.cgd)
        self.vg_max = float(vg_max)
        self._poly = None

    def target_polytope(self, target=TARGET):
        """(A, b, centre, radius): region {u : A u >= b} where `target` is the ground state, intersected with the
        gate box 0 <= v <= vg_max.  centre/radius = Chebyshev centre (None if the region is empty within the box)."""
        if self._poly is not None:
            return self._poly
        M = self.cinv
        t = np.asarray(target, float)
        rows, rhs = [], []
        for d in itertools.product((-1, 0, 1), repeat=len(t)):
            d = np.array(d, float)
            if not d.any():
                continue
            k = t + d
            if (k < 0).any():
                continue
            rows.append(2.0 * (t - k) @ M)
            rhs.append(t @ M @ t - k @ M @ k)
        # box: v = cgd_inv u in [0, vg_max]
        rows += list(self.cgd_inv) + list(-self.cgd_inv)
        rhs += [0.0] * len(t) + [-self.vg_max] * len(t)
        A, b = np.array(rows), np.array(rhs)
        nrm = np.linalg.norm(A, axis=1)
        n = len(t)
        c = np.zeros(n + 1); c[-1] = -1.0                       # maximise r
        res = linprog(c, A_ub=np.hstack([-A, nrm[:, None]]), b_ub=-b,
                      bounds=[(None, None)] * n + [(0, None)], method="highs")
        if res.status == 0 and res.x[-1] > 1e-9:
            self._poly = (A, b, res.x[:n], float(res.x[-1]))
        else:
            self._poly = (A, b, None, 0.0)
        return self._poly

    def region_centre_vg(self, target=TARGET):
        _, _, centre, _ = self.target_polytope(target)
        return None if centre is None else self.cgd_inv @ centre


def distance_to_polytope(u, A, b):
    """Euclidean distance (u-space) from u to {x : A x >= b}; 0 if inside."""
    u = np.asarray(u, float)
    if np.all(A @ u >= b - 1e-12):
        return 0.0
    res = minimize(lambda x: 0.5 * np.sum((x - u) ** 2), u, jac=lambda x: x - u, method="SLSQP",
                   constraints=[{"type": "ineq", "fun": lambda x: A @ x - b, "jac": lambda x: A}],
                   options={"maxiter": 200, "ftol": 1e-12})
    return float(np.linalg.norm(res.x - u))


class PlugInDecision:
    """Decision layer on a weighted particle set."""

    def __init__(self, pf, *, T: float, vg_max: float, target=TARGET, kT: float | None = None):
        self.target = np.asarray(target, float)
        self.kT = KB * T if kT is None else kT
        self.vg_max = float(vg_max)
        w = np.array([p.weight for p in pf.particles], float)
        self.w = w / w.sum()
        self.geo = [DeviceGeometry(p.kalman.params, vg_max) for p in pf.particles]
        self.CGD = np.stack([g.cgd for g in self.geo])          # (N,4,4)
        self.CINV = np.stack([g.cinv for g in self.geo])        # (N,4,4)
        n = len(self.target)
        self._bits = np.array(list(itertools.product((0, 1), repeat=n)), float)   # (16,4)

    def p_target(self, vg):
        """(N,) probability of the target under each particle at gate voltages vg."""
        a = self.CGD @ vg                                        # (N,4) continuous prediction
        cand = np.floor(a)[:, None, :] + self._bits[None]        # (N,16,4)
        cand = np.maximum(cand, 0.0)
        is_t = np.all(cand == self.target, axis=2)               # (N,16)
        allc = np.concatenate([cand, np.broadcast_to(self.target, (len(a), 1, len(self.target)))], axis=1)
        diff = allc - a[:, None, :]
        F = np.einsum("nki,nij,nkj->nk", diff, self.CINV, diff)  # (N,17)
        F[:, :-1][is_t] = np.inf                                 # target listed once
        z = -(F - F.min(axis=1, keepdims=True)) / self.kT
        e = np.exp(z)
        return e[:, -1] / e.sum(axis=1)

    def objective(self, vg):
        vg = np.clip(vg, 0.0, self.vg_max)
        return float(self.w @ self.p_target(vg))

    def choose(self, rng, n_local=60):
        starts = [g.region_centre_vg(self.target) for g in self.geo]
        starts = [s for s in starts if s is not None and np.all(np.isfinite(s))]
        if not starts:
            starts = [np.full(len(self.target), 0.5 * self.vg_max)]
        S = np.clip(np.array(starts), 0.0, self.vg_max)
        wmean = S.mean(axis=0)
        cands = np.vstack([S, wmean[None]])
        vals = np.array([self.objective(c) for c in cands])
        best, bestv = cands[int(np.argmax(vals))].copy(), float(vals.max())
        rad = 0.05 * self.vg_max
        for _ in range(n_local):
            trial = np.clip(best + rad * rng.standard_normal(best.shape), 0.0, self.vg_max)
            tv = self.objective(trial)
            if tv > bestv:
                best, bestv = trial, tv
            else:
                rad *= 0.93
        return best, bestv


def evaluate_task(pf, truth_params: DeviceParams, *, T: float, vg_max: float, rng, target=TARGET,
                  truth_geo: DeviceGeometry | None = None) -> dict:
    """One snapshot of the task metric for the current belief against the true device."""
    dec = PlugInDecision(pf, T=T, vg_max=vg_max, target=target)
    v_star, pbel = dec.choose(rng)
    tg = truth_geo or DeviceGeometry(truth_params, vg_max)
    occ = tg.env.query(v_star)
    A, b, centre, rad = tg.target_polytope(target)
    u = tg.cgd @ v_star
    d_reg = distance_to_polytope(u, A, b)
    d_cen = float(np.linalg.norm(u - centre)) if centre is not None else float("nan")
    return {"success": bool(np.all(occ == np.asarray(target))), "p_belief": float(pbel),
            "d_region": d_reg, "d_centre": d_cen, "region_radius": rad,
            "reachable": centre is not None,
            "margin": (d_cen / rad) if (centre is not None and rad > 0) else float("nan"),   # 0 = centre, 1 ~ edge
            "occupation": np.asarray(occ).tolist(),
            "v_star": np.asarray(v_star).tolist()}


def reference_points(truth_params: DeviceParams, *, vg_max: float, rng, n_random=64, target=TARGET) -> dict:
    """Reference rows for the table: random voltage (success rate over n_random draws) and the oracle (true centre)."""
    tg = DeviceGeometry(truth_params, vg_max)
    A, b, centre, rad = tg.target_polytope(target)
    out = {"oracle_success": centre is not None, "region_radius": rad}
    ok, dr = [], []
    for _ in range(n_random):
        v = rng.uniform(0.0, vg_max, size=len(target))
        ok.append(bool(np.all(tg.env.query(v) == target)))
        dr.append(distance_to_polytope(tg.cgd @ v, A, b))
    out["random_success_rate"] = float(np.mean(ok))
    out["random_d_region_mean"] = float(np.mean(dr))
    return out
