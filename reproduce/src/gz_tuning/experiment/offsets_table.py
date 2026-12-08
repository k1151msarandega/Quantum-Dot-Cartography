# src/gz_tuning/experiment/offsets_table.py
"""EXPLORATORY gate-offset arm (appendix; 20 seeds 2000-2019; not pre-registered).  Offsets of magnitude m (gate units) with random sign per gate, unknown to the filter; success is judged on the true device at v*+o.
Rows: matched (stored fresh_primary active arm, no offset) and offsets 0.5, 1, 2.  Reports n=120 success, margin, parameter calibration, and the paired margin ratio (positive = worse).   usage: python offsets_table.py <matched_dir> <off_dir>"""
import glob, json, sys
import numpy as np
rng = np.random.default_rng(0); md, od = sys.argv[1], sys.argv[2]; SEEDS = list(range(2000, 2020)); PN = ["Ec1", "Ec2", "a1", "a2", "Cx"]
def load(d): return {json.load(open(f))["seed"]: json.load(open(f)) for f in glob.glob(f"{d}/claim1_samp_utB_seed*.json")}
M = load(md); rows = {"matched": M, **{k: load(f"{od}/{k}") for k in ("off0.5", "off1", "off2")}}; reach = [s for s in SEEDS if M[s]["task_ref"]["reachable"]]
snap = lambda r, n=120: next(x for x in r["arms"]["active"] if x["n"] == n)
def boot(v, f=np.median): v = np.asarray(v, float); v = v[np.isfinite(v)]; b = [f(v[rng.integers(0, len(v), len(v))]) for _ in range(3000)]; return f(v), np.percentile(b, [2.5, 97.5])
print(f"20 seeds, {len(reach)} reachable; EXPLORATORY\n")
for k, X in rows.items():
    S = [snap(X[s]) for s in SEEDS]; m2 = np.array([x["m2"] for x in S]); pit = np.array([x["pit"] for x in S]); cov = ((pit > 0.05) & (pit < 0.95)).mean(0)
    line = f"{k:8s} median m2 {np.median(m2):8.1f} nRMSE median {np.median([x['nrmse'] for x in S]):.3f} coverage " + " ".join(f"{p}{c:.2f}" for p, c in zip(PN, cov))
    for n in (5, 20, 120):
        sc = np.mean([float(bool(snap(X[s], n).get("task", {}).get("success", False))) for s in reach]); mg = np.array([snap(X[s], n).get("task", {}).get("margin", np.nan) for s in reach], float)
        line += f" | n={n} success {sc:.2f} margin {np.nanmedian(mg):.3f}"
        if k != "matched":
            m0 = np.array([snap(M[s], n).get("task", {}).get("margin", np.nan) for s in reach], float); v, ci = boot(np.log2(np.maximum(mg, 1e-3) / np.maximum(m0, 1e-3))); line += f" (log2 ratio {v:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}])"
    print(line)

