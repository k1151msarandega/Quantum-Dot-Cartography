# src/gz_tuning/experiment/mismatch_table.py
"""Degradation under model mismatch: task success/margin at n and calibration vs the matched filter, same truths (seeds 100-129), reachable truths for task metrics.
usage: python mismatch_table.py <matched_dir> <label=dir> ..."""
import glob, json, sys
import numpy as np
from scipy.stats import kstest
rng = np.random.default_rng(0)
def load(d): return {json.load(open(f))["seed"]: json.load(open(f)) for f in glob.glob(f"{d}/claim1_samp_utB_seed*.json")}
runs = {"matched": load(sys.argv[1])}
for a in sys.argv[2:]: k, d = a.split("=", 1); runs[k] = load(d)
seeds = sorted(set.intersection(*[set(r) for r in runs.values()]) & set(range(100, 130)))
reach = [s for s in seeds if runs["matched"][s]["task_ref"]["reachable"]]
def boot(v, f):
    v = np.asarray(v, float); b = [f(v[rng.integers(0, len(v), len(v))]) for _ in range(3000)]; return f"{f(v):.2f} [{np.nanpercentile(b, 2.5):.2f},{np.nanpercentile(b, 97.5):.2f}]"
def snap(r, n):
    return next((s for s in r["arms"]["active"] if s["n"] == n and s.get("task") and "success" in s["task"]), None)
print(f"{len(seeds)} seeds, {len(reach)} reachable.  task metrics at n measurements (reachable): success [CI] | median margin [CI]")
for k, R in runs.items():
    line = f"{k:10s}"
    for n in (5, 20, 120):
        t = [snap(R[s], n)["task"] for s in reach]; line += f"  n={n}: {boot([x['success'] for x in t], np.nanmean)} | {boot([x['margin'] for x in t], np.nanmedian)}"
    print(line)
print("\ncalibration at the end (all truths): m2 median / trimmed mean / tails>45 | final nRMSE | 90% coverage per parameter | KS p per parameter")
for k, R in runs.items():
    L = [R[s]["arms"]["active"][-1] for s in seeds]; m = np.array([l["m2"] for l in L]); pit = np.array([l["pit"] for l in L]); cov = ((pit > 0.05) & (pit < 0.95)).mean(0); k_ = max(1, int(0.1 * len(m)))
    print(f"{k:10s}  {np.median(m):7.1f} {np.sort(m)[k_:-k_].mean():8.1f} {int((m > 45).sum()):3d} | {np.mean([l['nrmse'] for l in L]):.3f} | {np.round(cov, 2)} | {np.round([kstest(pit[:, j], 'uniform').pvalue for j in range(5)], 3)}")
