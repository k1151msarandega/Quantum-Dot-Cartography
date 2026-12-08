# src/gz_tuning/experiment/baselines_map.py
"""Point-estimate baselines on the SAME stored readings and the SAME plug-in task metrics.
Data: the first n readings of one stored arm (default sobol4d = non-adaptive, so every estimator sees identical data; 'active' = the filter's own readings).
Estimators (all maximise  log-likelihood + log-prior  of the exact generative model, ref_sampler.loglik / prior_logpdf; batched evaluation):
  de_map : differential evolution (global search, popsize 12 x 5, <= 60 generations)
  lbfgs  : L-BFGS-B from the prior mean, finite-difference gradient (local)
  nm     : Nelder-Mead from the prior mean (local)
Each theta_hat is turned into a one-particle belief and scored with task_success.evaluate_task (success, margin) like the filter.
usage: python baselines_map.py <result_dir> <seeds lo-hi> <out_dir> [arm=sobol4d] [n list e.g. 5,20,120]      (run from the experiment directory)"""
import json, os, sys, time
from types import SimpleNamespace as NS
import numpy as np
from scipy.optimize import differential_evolution, minimize
import claim1_rmse as C
import ref_sampler as RS
import task_success as TS
from kalman import vector_to_params

d, rng_s, out = sys.argv[1], sys.argv[2], sys.argv[3]
arm = sys.argv[4] if len(sys.argv) > 4 else "sobol4d"; NLIST = [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "5,20,120").split(",")]
lo, hi = [int(x) for x in rng_s.split("-")]; os.makedirs(out, exist_ok=True)
C.TRUTH_MODE, C.PRIOR_SCALE = "prior", 2.0; C.VG_RANGE = (0.0, 1.5 / 0.06); SC = 2.0
BIG = 1e12; BOUNDS = [(0.2, 4.5), (0.2, 4.5), (0.001, 0.2), (0.001, 0.2), (1e-4, 0.4)]

def make_obj(vgs, ys):
    def f_batch(th):                                  # th (M,5) -> (M,) negative log-posterior
        th = np.atleast_2d(th); ll = RS.loglik(th, vgs, ys); lp = RS.prior_logpdf(th, SC)
        v = -(ll + lp); return np.where(np.isfinite(v), v, BIG)
    return f_batch

def estimate(name, f_batch, th0, seed):
    t0 = time.time(); ne = [0]
    def f1(x): ne[0] += 1; return float(f_batch(x[None])[0])
    if name == "de_map":
        r = differential_evolution(lambda X: f_batch(X.T), BOUNDS, vectorized=True, updating="deferred", popsize=12, maxiter=60, tol=1e-8, polish=False, seed=seed, init="sobol")
        x = r.x
    elif name == "lbfgs":
        def jac(x):
            h = np.maximum(1e-4 * np.abs(x), 1e-7); P = np.repeat(x[None], 11, axis=0)
            P[1:6] += np.diag(h); P[6:] -= np.diag(h); v = f_batch(P); ne[0] += 1
            return (v[1:6] - v[6:]) / (2 * h)
        x = minimize(f1, th0, jac=jac, method="L-BFGS-B", bounds=BOUNDS, options={"maxiter": 60}).x
    else:
        x = minimize(f1, th0, method="Nelder-Mead", options={"maxfev": 250, "xatol": 1e-6, "fatol": 1e-6}).x
    return np.clip(x, [b[0] for b in BOUNDS], [b[1] for b in BOUNDS]), time.time() - t0

for seed in range(lo, hi + 1):
    fn = os.path.join(out, f"map_{arm}_seed{seed}.json")
    if os.path.exists(fn): continue
    r = json.load(open(f"{d}/claim1_samp_utB_seed{seed}.json")); C.set_truth(seed); truth = np.array(r["truth"])
    log = r["arm_logs"][arm]; res = {"seed": seed, "arm": arm, "truth": truth.tolist(), "reachable": r["task_ref"]["reachable"], "est": {}}
    th0 = np.array([2.0, 2.0, 0.06, 0.06, 0.06])
    for n in NLIST:
        vgs = np.array([l[0] for l in log[:n]]); ys = np.array([l[1] for l in log[:n]]); fb = make_obj(vgs, ys)
        for name in ("de_map", "lbfgs", "nm"):
            th, sec = estimate(name, fb, th0, seed)
            pf = NS(particles=[NS(weight=1.0, kalman=NS(params=vector_to_params(th, E_cm_intra1=0.3, E_cm_intra2=0.3)))])
            try: t = TS.evaluate_task(pf, C.GROUND_TRUTH, T=C.T, vg_max=C.VG_RANGE[1], rng=np.random.default_rng(777_000 + n))
            except Exception as e: t = {"error": repr(e)}
            res["est"][f"{name}@{n}"] = {"theta": th.tolist(), "z_prior_sd": ((th - truth) / np.array([0.6, 0.6, 0.03, 0.03, 0.06])).tolist(), "sec": sec, "task": t}
    json.dump(res, open(fn, "w"))
    print(f"[seed {seed}] " + " ".join(f"{k}:{'ok' if v['task'].get('success') else 'x'}/{v['task'].get('margin', float('nan')):.2f}" for k, v in res["est"].items()), flush=True)
