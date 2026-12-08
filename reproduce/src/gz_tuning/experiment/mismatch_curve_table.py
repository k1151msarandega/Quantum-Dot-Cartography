# src/gz_tuning/experiment/mismatch_curve_table.py
"""Pre-registered model-mismatch curve (fresh seeds 2000-2059, active arm, frozen configuration).  The matched row is the stored active arm of ../results/fresh_primary (verified bit-identical to a standalone rerun).
BREAK criteria (fixed in mismatch_spec.json before any mismatch run), evaluated at n=120 on all 60 truths / reachable truths:
  B1 calibration: 10%-trimmed mean m2 > 10      B2 coverage: nominal-90% coverage < 0.75 for ANY of the five parameters      B3 task: plug-in success lower than the matched row by more than 0.05 (reachable truths).
usage: python mismatch_curve_table.py <matched_dir> <label=dir> ...   (labels are printed in the order given)"""
import glob, json, sys
import numpy as np
rng = np.random.default_rng(0); SEEDS = list(range(2000, 2060)); PN = ["Ec1", "Ec2", "a1", "a2", "Ccross"]
def load(d): return {json.load(open(f))["seed"]: json.load(open(f)) for f in glob.glob(f"{d}/claim1_samp_utB_seed*.json")}
runs = {"matched": load(sys.argv[1])}
for a in sys.argv[2:]: k, d = a.split("=", 1); runs[k] = load(d)
seeds = [s for s in SEEDS if all(s in r for r in runs.values())]; reach = [s for s in seeds if runs["matched"][s]["task_ref"]["reachable"]]
def snap(r, n): return next((x for x in r["arms"]["active"] if x["n"] == n), None)
def task(r, n): s = snap(r, n); return s["task"] if s and s.get("task") and "success" in s["task"] else {"success": False, "margin": float("nan")}
def boot(v, f, B=3000): v = np.asarray(v, float); b = [f(v[rng.integers(0, len(v), len(v))]) for _ in range(B)]; return f(v), np.nanpercentile(b, [2.5, 97.5])
def trimmed(m): m = np.sort(np.asarray(m)); k = max(1, int(0.1 * len(m))); return m[k:-k].mean()
print(f"{len(seeds)} seeds with all rows present, {len(reach)} reachable.\n")
M = runs["matched"]; fails = {}
for k, R in runs.items():
    print(f"=== {k}")
    for n in (5, 20, 120):
        sc = np.array([float(task(R[s], n)["success"]) for s in reach]); sm = np.array([float(task(M[s], n)["success"]) for s in reach])
        mg = np.array([task(R[s], n).get("margin", np.nan) for s in reach], float); mm = np.array([task(M[s], n).get("margin", np.nan) for s in reach], float)
        d, ci = boot(sc - sm, np.mean); lr = np.log2(np.maximum(mg, 1e-3) / np.maximum(mm, 1e-3)); l, lci = boot(lr[np.isfinite(lr)], np.nanmedian)
        print(f"  n={n:3d} plug-in success {sc.mean():.2f} (matched {sm.mean():.2f}; diff {d:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]; discordant worse {int(((sm == 1) & (sc == 0)).sum())} better {int(((sm == 0) & (sc == 1)).sum())}) | median margin {np.nanmedian(mg):.3f} (matched {np.nanmedian(mm):.3f}), median log2 ratio {l:+.2f} [{lci[0]:+.2f},{lci[1]:+.2f}]")
    L = [snap(R[s], 120) for s in seeds]; m2 = np.array([l["m2"] for l in L]); pit = np.array([l["pit"] for l in L]); cov = ((pit > 0.05) & (pit < 0.95)).mean(0); nr = np.array([l["nrmse"] for l in L])
    tm = trimmed(m2); sc120 = float(np.mean([task(R[s], 120)["success"] for s in reach])); scm = float(np.mean([task(M[s], 120)["success"] for s in reach]))
    print(f"  n=120 calibration (all truths): median m2 {np.median(m2):.1f}, trimmed m2 {tm:.1f}, tails>45 {int((m2 > 45).sum())}, nRMSE mean {nr.mean():.3f} median {np.median(nr):.3f} | coverage " + " ".join(f"{p} {c:.2f}" for p, c in zip(PN, cov)))
    b1, b2, b3 = tm > 10, bool(cov.min() < 0.75), (scm - sc120) > 0.05; fails[k] = (b1, b2, b3)
    print(f"  BREAK criteria: B1 trimmed m2>10: {b1} | B2 any coverage<0.75: {b2} | B3 success drop>0.05: {b3}  -> {'BREAKS' if any((b1, b2, b3)) else 'holds'}")
print("\nSummary (B1 B2 B3):"); [print(f"  {k:10s} {v}") for k, v in fails.items()]
