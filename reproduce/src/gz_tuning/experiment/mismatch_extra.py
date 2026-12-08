# src/gz_tuning/experiment/mismatch_extra.py
"""Supplementary analysis of the pre-registered mismatch curve (not a pre-registered criterion; written after seeing mismatch_curve_table.py output - exploratory).
Per row at n=120, seeds 2000-2059: (a) TWO-SIDED calibration: median m2 relative to its target 4.35 (log2), per-parameter 90% coverage with bootstrap CIs over seeds, PIT KS p-values;
(b) margin: log2(mismatched margin / matched margin), median over reachable truths with bootstrap CI; POSITIVE = LARGER margin = FARTHER from the target-region centre = WORSE;
(c) bootstrap CIs for the break statistics (trimmed m2, minimum coverage) so borderline rows (T x0.5) can be labelled.
usage: python mismatch_extra.py <matched_dir> <mm_dir>"""
import glob, json, sys
import numpy as np
from scipy import stats
rng = np.random.default_rng(0); md, mm = sys.argv[1], sys.argv[2]; SEEDS = list(range(2000, 2060)); PN = ["Ec1", "Ec2", "a1", "a2", "Cx"]
def load(d): return {json.load(open(f))["seed"]: json.load(open(f)) for f in glob.glob(f"{d}/claim1_samp_utB_seed*.json")}
M = load(md); ROWS = ["ecm0.5", "ecm0.7", "ecm0.9", "ecm1.1", "ecm1.3", "ecm1.5", "T0.5", "T2", "sig0.5", "sig2"]; R = {"matched": M, **{k: load(f"{mm}/{k}") for k in ROWS}}
reach = [s for s in SEEDS if M[s]["task_ref"]["reachable"]]
def snap(r, n=120): return next(x for x in r["arms"]["active"] if x["n"] == n)
def trimmed(m): m = np.sort(np.asarray(m)); k = max(1, int(0.1 * len(m))); return m[k:-k].mean()
def boot(f, B=2000):
    v = [f(rng.integers(0, len(SEEDS), len(SEEDS))) for _ in range(B)]; return np.percentile(v, [2.5, 97.5])
def margin(r, n=120):
    t = snap(r, n).get("task"); return t["margin"] if t and "margin" in t else np.nan
print("TWO-SIDED CALIBRATION AND BREAK STATISTICS (n=120, 60 truths; 95% CIs bootstrap over seeds)")
print(f"{'row':8s} {'median m2':>9s} {'log2(med/4.35)':>14s} {'trim m2 [CI]':>24s} {'min cov [CI]':>20s}  coverage by parameter                          KS p by parameter")
for k, X in R.items():
    S = [snap(X[s]) for s in SEEDS]; m2 = np.array([x["m2"] for x in S]); pit = np.array([x["pit"] for x in S]); inside = ((pit > 0.05) & (pit < 0.95)).astype(float)
    tr = trimmed(m2); trci = boot(lambda i: trimmed(m2[i])); mc = inside.mean(0).min(); mci = boot(lambda i: inside[i].mean(0).min())
    ks = [stats.kstest(pit[:, j], "uniform").pvalue for j in range(5)]
    print(f"{k:8s} {np.median(m2):9.2f} {np.log2(np.median(m2) / 4.35):+14.2f} {tr:8.1f} [{trci[0]:6.1f},{trci[1]:8.1f}] {mc:6.2f} [{mci[0]:.2f},{mci[1]:.2f}]  " + " ".join(f"{p}{c:.2f}" for p, c in zip(PN, inside.mean(0))) + "   " + " ".join(f"{q:.3f}" for q in ks))
print("\nMARGIN: median log2(mismatched/matched) over reachable truths with bootstrap CI (positive = WORSE); medians of the margins")
for n in (5, 20, 120):
    print(f" n={n}")
    mm0 = np.array([margin(M[s], n) for s in reach], float)
    for k in ROWS:
        a = np.array([margin(R[k][s], n) for s in reach], float); l = np.log2(np.maximum(a, 1e-3) / np.maximum(mm0, 1e-3)); ok = np.isfinite(l)
        idx = np.arange(ok.sum()); b = [np.median(l[ok][rng.integers(0, ok.sum(), ok.sum())]) for _ in range(2000)]; ci = np.percentile(b, [2.5, 97.5])
        print(f"   {k:8s} margin {np.nanmedian(a):.3f} vs matched {np.nanmedian(mm0):.3f}  log2 ratio {np.median(l[ok]):+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}]  {'WORSE' if ci[0] > 0 else ('better' if ci[1] < 0 else 'no clear change')}")

