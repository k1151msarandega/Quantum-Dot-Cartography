# src/gz_tuning/experiment/fresh_summary.py
"""Calibration and paired-effect summary of the primary fresh run (active arm; controls active_random and sobol4d).  All 200 seeds for calibration, reachable truths for task metrics.
Per n: tails (m2>45), mean / median m2 (calibrated = ~5), mean nRMSE, per-parameter 90% central coverage from the stored PIT, KS p of the PIT against uniform (SBC test);
paired median log2 margin ratio (control/active) with a 95% cluster-bootstrap CI over seeds; false-alarm free reporting of success.   usage: python fresh_summary.py <dir>"""
import glob, json, sys
import numpy as np
from scipy.stats import kstest
rng = np.random.default_rng(0); D = {json.load(open(f))["seed"]: json.load(open(f)) for f in glob.glob(f"{sys.argv[1]}/claim1_samp_utB_seed*.json")}; seeds = sorted(D)
snap = lambda r, a, n: next(x for x in r["arms"][a] if x["n"] == n)
print(len(seeds), "seeds; parameters E_c1 E_c2 alpha1 alpha2 C_cross")
for n in (5, 20, 40, 80, 120):
    s = [snap(D[k], "active", n) for k in seeds]; m2 = np.array([x["m2"] for x in s]); pit = np.array([x["pit"] for x in s])
    print(f"n={n}: tails {int((m2>45).sum())}/{len(m2)} | m2 mean {m2.mean():.1f} median {np.median(m2):.1f} trimmed {m2[m2<=45].mean():.1f} | nRMSE {np.mean([x['nrmse'] for x in s]):.3f} | 90% coverage {np.round(((pit>0.05)&(pit<0.95)).mean(0),2)} | PIT KS p {np.round([kstest(pit[:, j], 'uniform').pvalue for j in range(5)], 3)}")
rs = [k for k in seeds if D[k]["task_ref"]["reachable"]]; print(f"\nreachable truths: {len(rs)}")
def lr(c, n):
    a = np.array([snap(D[k], "active", n)["task"]["margin"] for k in rs]); b = np.array([snap(D[k], c, n)["task"]["margin"] for k in rs]); return np.log2(np.maximum(b, 1e-3) / np.maximum(a, 1e-3))
for c in ("active_random", "sobol4d"):
    for n in (5, 20, 40, 80, 120):
        x = lr(c, n); x = x[np.isfinite(x)]; b = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(4000)]
        print(f"  {c:14s} n={n:3d}: median log2(margin control/active) {np.median(x):+.2f} [{np.percentile(b, 2.5):+.2f},{np.percentile(b, 97.5):+.2f}]  (x{2**np.median(x):.2f})")

