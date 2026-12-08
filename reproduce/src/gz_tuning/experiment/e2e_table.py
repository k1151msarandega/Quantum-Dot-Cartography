# src/gz_tuning/experiment/e2e_table.py
"""End-to-end comparison on the same truths: filter (active acquisition, plug-in v*) vs physics-free black-box tuners (best measured voltage).
Reachable truths only; bootstrap CI over seeds; paired exact sign test (McNemar) on success and Wilcoxon signed-rank on log margin, filter vs each tuner.
usage: python e2e_table.py <filter_active_dir> <e2e_dir>"""
import glob, json, sys
import numpy as np
from scipy.stats import binomtest, wilcoxon
rng = np.random.default_rng(0); NS = [1, 3, 5, 10, 20, 40, 80, 120]
F = {json.load(open(f))["seed"]: json.load(open(f)) for f in glob.glob(sys.argv[1] + "/claim1_samp_utB_seed*.json")}
E = {json.load(open(f))["seed"]: json.load(open(f)) for f in glob.glob(sys.argv[2] + "/e2e_seed*.json")}
seeds = sorted(s for s in E if s in F and E[s]["reachable"])
def fil(s, n):
    t = next(x["task"] for x in F[s]["arms"]["active"] if x["n"] == n and x.get("task") and "success" in x["task"]); return float(t["success"]), t["margin"]
V = {"filter (N=40, active)": lambda s, n: fil(s, n)}
for m in ("random", "nelder_mead", "gp_bo"): V[m] = (lambda m: lambda s, n: (float(E[s]["methods"][m][str(n)]["success"]), E[s]["methods"][m][str(n)]["margin"]))(m)
def ci(v, f):
    v = np.asarray(v, float); b = [f(v[rng.integers(0, len(v), len(v))]) for _ in range(3000)]; return f"{f(v):.2f} [{np.nanpercentile(b, 2.5):.2f},{np.nanpercentile(b, 97.5):.2f}]"
print(f"{len(seeds)} reachable truths.  success [95% CI] / median margin [CI] after n readings")
for k, g in V.items():
    print(f"{k:24s}" + "".join(f" n={n}: {ci([g(s, n)[0] for s in seeds], np.mean)} / {ci([g(s, n)[1] for s in seeds], np.nanmedian)} |" for n in (5, 20, 120)))
print("\npaired tests, filter vs tuner (exact McNemar p on success discordant pairs; Wilcoxon p on log2 margin ratio tuner/filter)")
for m in ("random", "nelder_mead", "gp_bo"):
    row = []
    for n in NS:
        a = np.array([fil(s, n)[0] for s in seeds]); b = np.array([V[m](s, n)[0] for s in seeds]); fw, bw = int(np.sum((a == 1) & (b == 0))), int(np.sum((a == 0) & (b == 1)))
        pm = binomtest(fw, fw + bw, 0.5).pvalue if fw + bw else 1.0
        lr = np.log2(np.maximum([V[m](s, n)[1] for s in seeds], 1e-3) / np.maximum([fil(s, n)[1] for s in seeds], 1e-3)); lr = lr[np.isfinite(lr)]
        pw = wilcoxon(lr).pvalue if np.any(lr != 0) else 1.0
        row.append(f"n={n}: {fw}-{bw} p={pm:.3f}, margin x{2 ** np.median(lr):.1f} p={pw:.3f}")
    print(f"{m:12s} " + " | ".join(row))
