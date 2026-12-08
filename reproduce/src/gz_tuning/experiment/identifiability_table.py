# src/gz_tuning/experiment/identifiability_table.py
"""Pre-registered empirical test of the E_cm scale-degeneracy prediction (frontier_spec.json), on the stored mismatch runs, seeds 2000-2059, n=120, all truths.
Derived prediction (homogeneity: F is linear in E, so the T=0 diagram is invariant under a common rescaling): a filter that assumes E_cm*m (m = mult = 1+delta) recovers
    E_c_hat   = E_c_true / m           (log-log: log(E_c_hat/E_c_true) = 0 + 1 * log(1/m))
    C_cross_hat - C_true = m*C_true - C_true = delta*C_true     (regress (C_hat - C_true) on delta*C_true: intercept 0, slope 1)
    alpha_hat = alpha_true             (log(alpha_hat/alpha_true) on log(1/m): slope 0)
Rows: matched (m=1, stored fresh_primary active arm) + the six E_cm rows.  Each observation is one (seed, row, dot); cluster bootstrap over SEEDS (all rows and dots of a seed resampled together).
Pre-registered tolerances: E_c slope in [0.7,1.3] and |intercept|<0.1; C_cross slope in [0.7,1.3] and |intercept|<0.01; alpha slope in [-0.15,0.15].  The prior shrinks E_c toward its mean, so slopes somewhat under 1 at large |delta| are expected and do not refute the degeneracy.
Negative controls (T and sigma rows, must NOT show a scale bias): median E_c_hat/E_c_true within [0.9,1.1].
usage: python identifiability_table.py <matched_dir> <mm_dir>"""
import glob, json, sys
import numpy as np
rng = np.random.default_rng(0); md, mm = sys.argv[1], sys.argv[2]; SEEDS = range(2000, 2060)
def get(d, s):
    r = json.load(open(f"{d}/claim1_samp_utB_seed{s}.json")); t = np.array(r["truth"]); e = np.array(r["arms"]["active"][-1]["err"]); return t, t + e
ROWS = {"matched": (md, 1.0), "ecm0.5": (f"{mm}/ecm0.5", 0.5), "ecm0.7": (f"{mm}/ecm0.7", 0.7), "ecm0.9": (f"{mm}/ecm0.9", 0.9), "ecm1.1": (f"{mm}/ecm1.1", 1.1), "ecm1.3": (f"{mm}/ecm1.3", 1.3), "ecm1.5": (f"{mm}/ecm1.5", 1.5)}
D = {}
for s in SEEDS:
    obs = []
    for k, (d, m) in ROWS.items():
        t, h = get(d, s); obs.append((m, t, h))
    D[s] = obs
def design(ss):
    xE, yE, xC, yC, xA, yA = [], [], [], [], [], []
    for s in ss:
        for m, t, h in D[s]:
            for j in (0, 1): xE.append(np.log(1 / m)); yE.append(np.log(max(h[j], 1e-9) / t[j])); xA.append(np.log(1 / m)); yA.append(np.log(h[2 + j] / t[2 + j]))
            xC.append((m - 1) * t[4]); yC.append(h[4] - t[4])
    return map(np.array, (xE, yE, xC, yC, xA, yA))
def fit(ss):
    xE, yE, xC, yC, xA, yA = design(ss); f = lambda x, y: np.polyfit(x, y, 1)
    return f(xE, yE), f(xC, yC), f(xA, yA)
seeds = list(SEEDS); est = fit(seeds); B = []
for _ in range(2000): B.append(fit([seeds[i] for i in rng.integers(0, len(seeds), len(seeds))]))
B = np.array([[*b[0], *b[1], *b[2]] for b in B]); ci = np.percentile(B, [2.5, 97.5], axis=0)
names = [("E_c    log-log slope", 0, (0.7, 1.3)), ("E_c    log-log intercept", 1, (-0.1, 0.1)), ("C_cross slope", 2, (0.7, 1.3)), ("C_cross intercept", 3, (-0.01, 0.01)), ("alpha  log-log slope", 4, (-0.15, 0.15)), ("alpha  log-log intercept", 5, (-0.1, 0.1))]
flat = [*est[0], *est[1], *est[2]]
print(f"{len(seeds)} seeds x {len(ROWS)} rows; cluster bootstrap over seeds (2000 resamples)")
for nm, i, (lo, hi) in names: print(f"  {nm:26s} {flat[i]:+.3f} [{ci[0][i]:+.3f},{ci[1][i]:+.3f}]  tolerance [{lo:+.2f},{hi:+.2f}]  {'PASS' if lo <= flat[i] <= hi else 'FAIL'}")
print("\nPer-row medians of the ratios (predicted E_c 1/m, C_cross m, alpha 1):")
for k, (d, m) in ROWS.items():
    R = np.array([[*(D[s][list(ROWS).index(k)][2][:2] / D[s][list(ROWS).index(k)][1][:2]), *(D[s][list(ROWS).index(k)][2][2:4] / D[s][list(ROWS).index(k)][1][2:4]), D[s][list(ROWS).index(k)][2][4] / D[s][list(ROWS).index(k)][1][4]] for s in seeds])
    print(f"  {k:8s} m={m:.1f} E_c {np.median(R[:, :2]):.3f} (pred {1/m:.3f})  C_cross {np.median(R[:, 4]):.3f} (pred {m:.3f})  alpha {np.median(R[:, 2:4]):.3f}")
print("\nNegative controls (median E_c_hat/E_c_true, tolerance [0.9,1.1]):")
for k in ("T0.5", "T2", "sig0.5", "sig2"):
    R = []
    for s in seeds: t, h = get(f"{mm}/{k}", s); R += list(h[:2] / t[:2])
    v = np.median(R); print(f"  {k:7s} {v:.3f}  {'PASS' if 0.9 <= v <= 1.1 else 'FAIL'}")
