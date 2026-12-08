# src/gz_tuning/experiment/rank_table.py
"""Arm ranking within one result dir (all arms on the same truths and the same filter): reachable truths, task success and median margin at n, paired vs 'active'
(exact McNemar on success, Wilcoxon on log2 margin ratio), and parameter calibration (tails m2>45, median m2, nRMSE) at n=120.   usage: python rank_table.py <dir> [ns=5,20,40,80,120]"""
import glob, json, sys
import numpy as np
from scipy.stats import binomtest, wilcoxon
D = {json.load(open(f))["seed"]: json.load(open(f)) for f in glob.glob(f"{sys.argv[1]}/claim1_samp_utB_seed*.json")}
NS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "5,20,40,80,120").split(",")]
arms = ["active", "active_random", "sobol4d"]; seeds = sorted(s for s in D if D[s]["task_ref"]["reachable"] and all(a in D[s]["arms"] for a in arms))
print(len(D), "seeds,", len(seeds), "reachable")
def task(s, a, n):
    x = next((x for x in D[s]["arms"][a] if x["n"] == n and x.get("task") and "success" in x["task"]), None); return x["task"] if x else None
for n in NS:
    print(f"n={n}")
    for a in arms:
        t = [task(s, a, n) for s in seeds]; ok = np.array([float(x["success"]) for x in t]); mg = np.array([x["margin"] for x in t]); line = f"  {a:14s} success {ok.mean():.2f} median margin {np.nanmedian(mg):.2f}"
        if a != "active":
            ta = [task(s, "active", n) for s in seeds]; oa = np.array([float(x["success"]) for x in ta]); ma = np.array([x["margin"] for x in ta])
            fw, bw = int(((oa == 1) & (ok == 0)).sum()), int(((oa == 0) & (ok == 1)).sum()); pm = binomtest(fw, fw + bw, .5).pvalue if fw + bw else 1.0
            lr = np.log2(np.maximum(mg, 1e-3) / np.maximum(ma, 1e-3)); lr = lr[np.isfinite(lr)]; pw = wilcoxon(lr).pvalue if np.any(lr != 0) else 1.0
            line += f" || vs active: success discordant {fw}-{bw} p={pm:.3f} | margin x{2 ** np.median(lr):.2f} p={pw:.4f}"
        print(line)
print("calibration at n=120 (all seeds):")
for a in arms:
    s120 = [next(x for x in D[s]["arms"][a] if x["n"] == 120) for s in sorted(D)]; m2 = np.array([x["m2"] for x in s120])
    print(f"  {a:14s} tails {int((m2>45).sum())}/{len(m2)} median m2 {np.median(m2):.1f} mean nRMSE {np.mean([x['nrmse'] for x in s120]):.3f}")
