# src/gz_tuning/experiment/repro20_check.py
"""Distributional reproduction check (added 2026-11-13, criteria fixed BEFORE the first run on the check seeds).
Runs on the primary active arm, n=120, seeds 2000-2019 written by `reproduce.sh repro20` (or by `full`).
Reference = the 180 reference seeds 2020-2199 (repro20_reference.json); seeds 2000-2019 are left out so the check is not comparing a seed set with itself.
Per-seed values are NOT compared (trajectories diverge across hardware).  For the 20-seed statistics T(m2) = 10%-trimmed mean of m2, T(nRMSE) = mean nRMSE,
the acceptance interval is the central 95% of the same statistic over 20000 random 20-seed subsets (without replacement) of the 180 reference seeds.
PASS requires: T(m2) and T(nRMSE) inside their intervals, AND every parameter's 90% coverage over the 20 seeds >= 0.70 (the 2.5% Binomial(20, 0.9) lower tail is about 0.75, 0.70 leaves a little slack).
Other outcomes are reported as OUTSIDE, with the number, not explained away.   usage: python repro20_check.py <results_root>"""
import json, os, sys
import numpy as np
from scipy.stats import trim_mean
root = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__))
ref = json.load(open(os.path.join(here, "repro20_reference.json")))["seeds"]; R = [ref[str(s)] for s in range(2020, 2200)]
got = []
for s in range(2000, 2020):
    p = f"{root}/primary/claim1_samp_utB_seed{s}.json"
    if not os.path.exists(p): print(f"missing {p}"); sys.exit(2)
    got.append(next(a for a in json.load(open(p))["arms"]["active"] if a["n"] == 120))
def stats(rows): return trim_mean([r["m2"] for r in rows], 0.1), float(np.mean([r["nrmse"] for r in rows])), np.mean([[0.05 <= u <= 0.95 for u in r["pit"]] for r in rows], axis=0)
rng = np.random.default_rng(0); sub = [stats([R[i] for i in rng.choice(180, 20, replace=False)]) for _ in range(20000)]
m2s, nr = np.array([x[0] for x in sub]), np.array([x[1] for x in sub]); lo_m, hi_m = np.percentile(m2s, [2.5, 97.5]); lo_n, hi_n = np.percentile(nr, [2.5, 97.5])
g = stats(got); r180 = stats(R); ok_m = lo_m <= g[0] <= hi_m; ok_n = lo_n <= g[1] <= hi_n; ok_c = bool(np.all(g[2] >= 0.70))
print(f"trimmed m2   got {g[0]:7.2f}   reference(180) {r180[0]:7.2f}   95% interval for 20 seeds [{lo_m:.2f}, {hi_m:.2f}]  {'inside' if ok_m else 'OUTSIDE'}")
print(f"mean nRMSE   got {g[1]:7.4f}   reference(180) {r180[1]:7.4f}   95% interval for 20 seeds [{lo_n:.4f}, {hi_n:.4f}]  {'inside' if ok_n else 'OUTSIDE'}")
print("90% coverage per parameter (E_c1, E_c2, alpha1, alpha2, C_cross):  got " + " ".join(f"{c:.2f}" for c in g[2]) + "   reference " + " ".join(f"{c:.2f}" for c in r180[2]) + f"   {'all >= 0.70' if ok_c else 'BELOW 0.70'}")
print("REPRO20: " + ("PASS" if ok_m and ok_n and ok_c else "OUTSIDE (report the numbers above; do not retune)")); sys.exit(0 if ok_m and ok_n and ok_c else 1)
