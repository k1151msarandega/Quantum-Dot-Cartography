# src/gz_tuning/experiment/endtoend_baselines.py
"""End-to-end black-box tuners (no physics model): each chooses its own gate voltages within the measurement budget and is scored on a physics-free
objective, the squared distance between the reading and the target occupation,  score(v) = || y(v) - (1,1,1,1) ||^2,  y = the simulator's sampled readout.
Recommendation after n readings = the measured voltage with the lowest score so far (the same rule for every tuner).  Success / margin are then
evaluated on the true device exactly as for the filter (ground state at that voltage == target; margin = d_centre / Chebyshev radius).
Tuners: random search | Nelder-Mead (box centre start, restarts from random points when it converges early) | GP-BO (Matern-5/2 ARD GP, expected improvement over 3000 random + local candidates, 8 random initial points).
usage: python endtoend_baselines.py <seed_lo> <seed_hi> <out_dir> [budget=120]   (run from the experiment directory; same truths as the grid: prior_scale 2, gate box 1.5/0.06)"""
import json, os, sys, time, warnings
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
import claim1_rmse as C
import task_success as TS
from qarray_env import QArrayEnv

warnings.filterwarnings("ignore")
lo, hi, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; BUDGET = int(sys.argv[4]) if len(sys.argv) > 4 else 120
C.TRUTH_MODE, C.PRIOR_SCALE, C.CHANNEL = "prior", 2.0, "sampled"; C.VG_RANGE = (0.0, 1.5 / 0.06); VMAX = C.VG_RANGE[1]
TARGET = np.ones(4); NS = [1, 2, 3, 5, 8, 10, 20, 40, 80, 120]; os.makedirs(out, exist_ok=True)

class Budget(Exception): pass

class Problem:
    def __init__(self, gt, noise, rng):
        self.gt, self.noise, self.rng, self.v, self.s = gt, noise, rng, [], []
    def __call__(self, v):
        if len(self.s) >= BUDGET: raise Budget()
        v = np.clip(np.asarray(v, float), 0.0, VMAX); y = C.observe(self.gt, v, self.rng, self.noise)
        self.v.append(v); self.s.append(float(np.sum((y - TARGET) ** 2))); return self.s[-1]

def run_random(p, rng):
    try:
        while True: p(rng.uniform(0, VMAX, 4))
    except Budget: pass

def run_nm(p, rng):
    x0 = np.full(4, VMAX / 2)
    try:
        while True:
            minimize(p, x0, method="Nelder-Mead", options={"initial_simplex": x0 + np.vstack([np.zeros(4), 0.2 * VMAX * np.eye(4)]), "xatol": 1e-3, "fatol": 1e-3, "maxfev": BUDGET})
            x0 = rng.uniform(0, VMAX, 4)                                          # converged early: restart elsewhere
    except Budget: pass

def run_gpbo(p, rng):
    try:
        for _ in range(8): p(rng.uniform(0, VMAX, 4))
        while True:
            X = np.array(p.v) / VMAX; y = np.array(p.s); mu_y, sd_y = y.mean(), y.std() + 1e-9
            k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=np.full(4, 0.3), length_scale_bounds=(0.03, 3.0), nu=2.5) + WhiteKernel(0.05, (1e-4, 1.0))
            gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=0, random_state=int(rng.integers(1 << 30))).fit(X, (y - mu_y) / sd_y)
            best = X[int(np.argmin(y))]
            cand = np.vstack([rng.uniform(0, 1, (2000, 4)), np.clip(best + 0.05 * rng.standard_normal((1000, 4)), 0, 1)])
            m, s = gp.predict(cand, return_std=True); f0 = (y.min() - mu_y) / sd_y; z = (f0 - m) / np.maximum(s, 1e-9)
            ei = (f0 - m) * norm.cdf(z) + s * norm.pdf(z); p(cand[int(np.argmax(ei))] * VMAX)
    except Budget: pass

def evaluate(tg, poly, v):
    A, b, centre, rad = poly; occ = tg.env.query(v); u = tg.cgd @ v
    return {"success": bool(np.all(occ == TARGET)), "margin": (float(np.linalg.norm(u - centre)) / rad) if centre is not None and rad > 0 else float("nan")}

for seed in range(lo, hi + 1):
    fn = os.path.join(out, f"e2e_seed{seed}.json")
    if os.path.exists(fn): continue
    C.set_truth(seed); gt = QArrayEnv(C.GROUND_TRUTH); tg = TS.DeviceGeometry(C.GROUND_TRUTH, VMAX); poly = tg.target_polytope(); noise = C.GaussianReadoutNoise(0.05); t0 = time.time()
    res = {"seed": seed, "reachable": poly[2] is not None, "methods": {}}
    for name, fn_ in (("random", run_random), ("nelder_mead", run_nm), ("gp_bo", run_gpbo)):
        rng = np.random.default_rng(10_000_000 + seed * 10 + len(res["methods"])); p = Problem(gt, noise, rng); fn_(p, rng); res["methods"][name] = {}
        for n in NS:
            j = int(np.argmin(p.s[:n])); res["methods"][name][str(n)] = {**evaluate(tg, poly, p.v[j]), "best_score": p.s[j]}
    json.dump(res, open(fn, "w"))
    print(f"[seed {seed}] reach={res['reachable']} " + " ".join(f"{m}@120:{'ok' if r['120']['success'] else 'x'}/{r['120']['margin']:.2f}" for m, r in res["methods"].items()) + f" ({time.time()-t0:.0f}s)", flush=True)
