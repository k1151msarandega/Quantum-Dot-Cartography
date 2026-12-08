# src/gz_tuning/experiment/offsets_aug_table.py
"""Offsets, augmented-state filter: stopping-rule table (offsets_aug_spec.json).  usage: python offsets_aug_table.py <aug_dir> <nominal_dir> <seed_lo> <seed_hi>
Reports at n=120, per row (augmented / nominal with offsets present): trimmed (10%) mean m2, median m2, median nRMSE, 90% coverage of the five device parameters and of the four offsets
(PIT of the truth under the particle mixture, central 90%), plug-in success (reachable seeds), margin, and the paired log2 margin ratio (positive = larger margin = worse).
PASS (pre-registered): trimmed m2 < 10 and every offset's coverage >= 0.75."""
import glob, json, sys
import numpy as np
from scipy.stats import trim_mean
rng = np.random.default_rng(0); ad, nd, lo, hi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); SEEDS = range(lo, hi + 1); PN = ["Ec1", "Ec2", "a1", "a2", "Cx"]
def load(d): return {json.load(open(f))["seed"]: json.load(open(f)) for f in glob.glob(f"{d}/claim1_samp_utB_seed*.json")}
snap = lambda r, n=120: next(x for x in r["arms"]["active"] if x["n"] == n)
def boot(v, f=np.median):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; b = [f(v[rng.integers(0, len(v), len(v))]) for _ in range(4000)]; return f(v), np.percentile(b, [2.5, 97.5])
A, N = load(ad), load(nd); seeds = [s for s in SEEDS if s in A and s in N]; reach = [s for s in seeds if A[s]["task_ref"]["reachable"]]
print(f"seeds {seeds[0]}-{seeds[-1]} ({len(seeds)} done), {len(reach)} reachable\n")
res = {}
for name, X in (("augmented", A), ("nominal", N)):
    S = [snap(X[s]) for s in seeds]; m2 = np.array([x["m2"] for x in S]); pit = np.array([x["pit"] for x in S]); cov = ((pit > 0.05) & (pit < 0.95)).mean(0)
    line = f"{name:10s} trimmed m2 {trim_mean(m2, 0.1):9.1f}  median m2 {np.median(m2):8.1f}  median nRMSE {np.median([x['nrmse'] for x in S]):.3f}\n   theta coverage " + " ".join(f"{p}:{c:.2f}" for p, c in zip(PN, cov))
    if "off_pit" in S[0]:
        op = np.array([x["off_pit"] for x in S]); oc = ((op > 0.05) & (op < 0.95)).mean(0); err = np.array([np.abs(np.array(x["off_mean"]) - np.array(x["off_true"])) for x in S]); sdv = np.array([x["off_sd"] for x in S])
        line += "\n   offset coverage " + " ".join(f"o{g + 1}:{c:.2f}" for g, c in enumerate(oc)) + f"   median |error| " + " ".join(f"{e:.2f}" for e in np.median(err, 0)) + "   median posterior SD " + " ".join(f"{e:.2f}" for e in np.median(sdv, 0))
        res[name] = (trim_mean(m2, 0.1), oc)
    sc = np.mean([float(bool(snap(X[s]).get("task", {}).get("success", False))) for s in reach]); mg = np.array([snap(X[s]).get("task", {}).get("margin", np.nan) for s in reach], float)
    line += f"\n   success {sc:.2f} ({len(reach)} reachable)  median margin {np.nanmedian(mg):.3f}"; print(line)
mgA = np.array([snap(A[s]).get("task", {}).get("margin", np.nan) for s in reach], float); mgN = np.array([snap(N[s]).get("task", {}).get("margin", np.nan) for s in reach], float)
v, ci = boot(np.log2(np.maximum(mgA, 1e-3) / np.maximum(mgN, 1e-3))); print(f"\npaired log2(margin augmented / nominal) {v:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}]  (positive = augmented margin larger = worse)")
if "augmented" in res:
    t, oc = res["augmented"]; ok = t < 10 and oc.min() >= 0.75; print(f"\nSTOPPING RULE: trimmed m2 {t:.1f} (< 10: {t < 10}); min offset coverage {oc.min():.2f} (>= 0.75: {oc.min() >= 0.75})  ->  {'PASS' if ok else 'FAIL'}")
