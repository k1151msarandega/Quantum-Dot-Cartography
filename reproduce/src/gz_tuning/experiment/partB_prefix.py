# src/gz_tuning/experiment/partB_prefix.py
"""Part B at several n (inference question, SAME readings): for prefixes n of the filter's own active readings, the exact reference posterior (ref_sampler.smc_posterior) is sampled and scored under the
same two decision rules as the filter:  plug-in at the posterior mean, and the Bayes decision under the belief (PlugInDecision on 100 posterior draws).  Stores both task results, theta error and the draws.
The filter's own stored task snapshots (Bayes decision) and its posterior mean (plug-in) come from the run directory.   usage: python partB_prefix.py <active_dir> <seeds lo-hi> <out_dir> [M=500] [ns=5,20,120]"""
import json, os, sys, time
from types import SimpleNamespace as NS
import numpy as np
import claim1_rmse as C
import ref_sampler as RS
import task_success as TS
from kalman import vector_to_params

d, rng_s, out = sys.argv[1], sys.argv[2], sys.argv[3]; M = int(sys.argv[4]) if len(sys.argv) > 4 else 500; NLIST = [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "5,20,120").split(",")]
lo, hi = [int(x) for x in rng_s.split("-")]; os.makedirs(out, exist_ok=True)
C.TRUTH_MODE, C.PRIOR_SCALE = "prior", 2.0; C.VG_RANGE = (0.0, 1.5 / 0.06); VMAX = C.VG_RANGE[1]
SD = np.array([0.5895, 0.5816, 0.0283, 0.028, 0.059])

def belief(thetas):
    return NS(particles=[NS(weight=1.0 / len(thetas), kalman=NS(params=vector_to_params(np.asarray(t, float), E_cm_intra1=0.3, E_cm_intra2=0.3))) for t in thetas])
def task(thetas, n, seed):
    try: return TS.evaluate_task(belief(thetas), C.GROUND_TRUTH, T=C.T, vg_max=VMAX, rng=np.random.default_rng(777_000 + n))
    except Exception as e: return {"success": False, "margin": float("nan"), "error": repr(e)}

for seed in range(lo, hi + 1):
    fn = os.path.join(out, f"pb_seed{seed}.json")
    if os.path.exists(fn): continue
    r = json.load(open(f"{d}/claim1_samp_utB_seed{seed}.json"))
    if not r["task_ref"]["reachable"]: continue
    C.set_truth(seed); truth = np.array(r["truth"]); log = r["arm_logs"]["active"]; res = {"seed": seed, "truth": truth.tolist(), "n": {}}; t0 = time.time()
    for n in NLIST:
        vgs = np.array([l[0] for l in log[:n]]); ys = np.array([l[1] for l in log[:n]])
        th, info = RS.smc_posterior(vgs, ys, scale=2.0, M=M, seed=seed); mu = th.mean(0); sub = th[np.random.default_rng(seed).choice(len(th), 100, replace=False)]
        res["n"][str(n)] = {"ref_mean": mu.tolist(), "ref_nrmse": float(np.sqrt(np.mean(((mu - truth) / SD) ** 2))), "ref_plugin": task([mu], n, seed), "ref_bayes": task(sub, n, seed), "draws": sub.tolist()}
    json.dump(res, open(fn, "w"))
    print(f"[seed {seed}] " + " ".join(f"n={n}: plug {'ok' if res['n'][str(n)]['ref_plugin']['success'] else 'x'}/{res['n'][str(n)]['ref_plugin']['margin']:.2f} bayes {'ok' if res['n'][str(n)]['ref_bayes']['success'] else 'x'}/{res['n'][str(n)]['ref_bayes']['margin']:.2f}" for n in NLIST) + f" ({time.time()-t0:.0f}s)", flush=True)
