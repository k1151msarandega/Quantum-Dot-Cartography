# src/gz_tuning/experiment/ecm_remedy_table.py
"""Pre-registered test of the E_cm-marginalising remedy (ecm_remedy_spec.json).  Seeds 2000-2059, n=120, all truths for calibration / reachable truths for task.
Rows (truth E_cm): T0.21, T0.30, T0.39.  Filters: NOMINAL (E_cm fixed at 0.3; T0.30 is the stored matched row) and REMEDY (E_cm on the grid 0.15..0.45 step 0.05, uniform prior).  Paired by seed.
Predictions (can fail):  R1 at T0.21 and T0.39 the remedy row passes B1 (trimmed m2<=10) and B2 (every parameter's 90% coverage>=0.75); the nominal row is the control and is expected to break (if it does not, R1 is vacuous).
R2 the E_c posterior SD is wider with the remedy: median paired log2 ratio (remedy/nominal) of E_c SD > 0 with the 95% bootstrap CI excluding 0, at all three truths.
R3 plug-in success at n=120 (reachable) is within 0.05 of the nominal row at all three truths (paired difference point estimate >= -0.05).   R4 at T0.30 the remedy passes B1 and B2 (the cost of not knowing E_cm does not break calibration).
usage: python ecm_remedy_table.py <nominal_T0.30_dir> <nominal_T0.21_dir> <nominal_T0.39_dir> <remedy_T0.21_dir> <remedy_T0.30_dir> <remedy_T0.39_dir>"""
import glob, json, sys
import numpy as np
from scipy import stats
rng = np.random.default_rng(0); SEEDS = list(range(2000, 2060)); PN = ["Ec1", "Ec2", "a1", "a2", "Cx"]
def load(d): return {json.load(open(f))["seed"]: json.load(open(f)) for f in glob.glob(f"{d}/claim1_samp_utB_seed*.json")}
D = dict(zip(["n30", "n21", "n39", "r21", "r30", "r39"], [load(d) for d in sys.argv[1:7]]))
def snap(r, n=120): return next(x for x in r["arms"]["active"] if x["n"] == n)
def trimmed(m): m = np.sort(np.asarray(m)); k = max(1, int(0.1 * len(m))); return m[k:-k].mean()
def boot(v, f=np.median, B=3000): v = np.asarray(v, float); v = v[np.isfinite(v)]; b = [f(v[rng.integers(0, len(v), len(v))]) for _ in range(B)]; return f(v), np.percentile(b, [2.5, 97.5])
def calib(X):
    S = [snap(X[s]) for s in SEEDS if s in X]; m2 = np.array([x["m2"] for x in S]); pit = np.array([x["pit"] for x in S]); cov = ((pit > 0.05) & (pit < 0.95)).mean(0); return len(S), np.median(m2), trimmed(m2), cov
res = {}
for T in ("21", "30", "39"):
    N, R = D[f"n{T}"], D[f"r{T}"]; ss = [s for s in SEEDS if s in N and s in R]; reach = [s for s in ss if N[s]["task_ref"]["reachable"]]
    print(f"=== truth E_cm 0.{T}: {len(ss)} paired seeds, {len(reach)} reachable")
    out = {}
    for nm, X in (("nominal", N), ("remedy", R)):
        n, med, tr, cov = calib({s: X[s] for s in ss}); b1, b2 = tr <= 10, bool(cov.min() >= 0.75); out[nm] = (b1, b2)
        print(f"  {nm:8s} median m2 {med:9.2f}  trimmed m2 {tr:9.1f} (B1 pass {b1})  coverage " + " ".join(f"{p} {c:.2f}" for p, c in zip(PN, cov)) + f"  (B2 pass {b2})")
    sd = np.array([np.log2(snap(R[s])["sigma"][0] / snap(N[s])["sigma"][0]) for s in ss]); sd2 = np.array([np.log2(snap(R[s])["sigma"][1] / snap(N[s])["sigma"][1]) for s in ss]); v, ci = boot(np.concatenate([sd, sd2]))
    print(f"  R2 E_c posterior SD, median log2(remedy/nominal) {v:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}]  -> {'holds' if ci[0] > 0 else 'FAILS'}")
    for n in (5, 20, 120):
        t = lambda X, s: float(bool(snap(X[s], n).get("task", {}).get("success", False))); d = np.array([t(R, s) - t(N, s) for s in reach]); v, ci = boot(d, np.mean)
        mg = lambda X, s: snap(X[s], n).get("task", {}).get("margin", np.nan); lr = np.array([np.log2(max(mg(R, s), 1e-3) / max(mg(N, s), 1e-3)) for s in reach]); lv, lci = boot(lr)
        print(f"  n={n:3d} plug-in success remedy-nominal {v:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] (R3 {'holds' if n != 120 or v >= -0.05 else 'FAILS'} at n=120) | margin log2(remedy/nominal) {lv:+.2f} [{lci[0]:+.2f},{lci[1]:+.2f}] (positive = remedy worse)")
    em = [(snap(R[s]).get("ecm_mean"), snap(R[s]).get("ecm_sd")) for s in ss if snap(R[s]).get("ecm_mean") is not None]
    if em: print(f"  remedy's posterior E_cm: mean of means {np.mean([e[0] for e in em]):.3f}, mean SD {np.mean([e[1] for e in em]):.3f}  (truth 0.{T}; descriptive only)")
    res[T] = out
print("\nSUMMARY  R1 (T21,T39 remedy passes B1&B2; nominal breaks):", {T: (res[T]["remedy"], res[T]["nominal"]) for T in ("21", "39")}, " R4 (T30 remedy passes):", res["30"]["remedy"])
