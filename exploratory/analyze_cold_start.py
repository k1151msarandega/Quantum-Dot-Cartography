"""EXPLORATORY (not pre-registered). Tables for the cold-start (widened-prior) study.
usage: python analyze_cold_start.py <out_root>      with  <out_root>/A_m{1,2,3,5}  (Arm A, seeds 2000-2199)  and  <out_root>/B_m{2,3,5}  (Arm B, seeds 2000-2059).
Prints: (1) Arm A/B success, margin, coverage; paired Arm B vs 1x; (2) success vs readings; (3) estimation errors; (4) are Arm A's reachable devices
clustered in easy regions (reachable vs unreachable truth parameters, success by region-radius tercile)."""
import sys
import numpy as np
from scipy.stats import mannwhitneyu
from _setup import load_runs, snap, boot
root = sys.argv[1]
A = {m: load_runs(f"{root}/A_m{m}") for m in (1, 2, 3, 5)}
B = {m: load_runs(f"{root}/B_m{m}") for m in (2, 3, 5)}
S5 = lambda r: snap(r, 5)

def row(label, R):
    reach = [r for r in R if r["task_ref"]["reachable"]]
    f = lambda g: np.mean([g(r) for r in reach])
    n5 = [S5(r)["task"] for r in reach]
    sc = boot([t["success"] for t in n5]); mg = boot([t["margin"] for t in n5], np.nanmedian)
    m2 = np.array([S5(r)["m2"] for r in R]); pit = np.array([S5(r)["pit"] for r in R]); cov = ((pit > .05) & (pit < .95)).mean()
    print(f'{label:<22}{len(R):>4}{len(reach):>5} | {f(lambda r: r["task_ref"]["prior_mean_success"]):>5.2f} {f(lambda r: r["prior"]["task"]["success"]):>6.2f} {f(lambda r: r["task_ref"]["random_success_rate"]):>6.3f} | '
          f'{sc[0]:.2f} [{sc[1]:.2f},{sc[2]:.2f}] {mg[0]:>6.2f} [{mg[1]:.2f},{mg[2]:.2f}] | {np.median(m2):>7.1f} {cov:>5.2f}')
print(f'{"design / prior width":<22}{"N":>4}{"reach":>5} | {"n=0 prior-mean":>5} {"n=0 belief":>6} {"rand V":>6} | {"n=5 success [95% CI]":<18} {"n=5 margin [95% CI]":<26} | {"med m2":>7} {"cov90":>5}')
print("A. devices drawn from the widened prior (calibrated prior)")
for m in (1, 2, 3, 5): row(f"  {m}x", list(A[m].values()))
print("B. paper's devices, filter prior widened (paired)")
base = A[1]
for m in (2, 3, 5):
    W = B[m]; seeds = sorted(set(W) & set(base)); row(f"  {m}x filter", [W[s] for s in seeds])
    reach = [s for s in seeds if base[s]["task_ref"]["reachable"] and W[s]["task_ref"]["reachable"]]
    d = np.array([float(S5(W[s])["task"]["success"]) - float(S5(base[s])["task"]["success"]) for s in reach])
    lr = np.array([np.log2(S5(W[s])["task"]["margin"] / S5(base[s])["task"]["margin"]) for s in reach]); lr = lr[np.isfinite(lr)]
    b = boot(lr, np.median)
    print(f"      paired vs 1x, same {len(reach)} devices: success diff {d.mean():+.2f}; median log2 margin ratio {b[0]:+.2f} [{b[1]:+.2f},{b[2]:+.2f}] (positive = worse)")

print("\nsuccess vs readings (reachable devices) and reachable fraction")
print(f'{"":<22}{"reach/N":>9}   n=1   n=2   n=3   n=5')
def curve(label, R):
    reach = [r for r in R if r["task_ref"]["reachable"]]
    print(f'{label:<22}{len(reach):>4}/{len(R):<4}' + "".join(f'{np.mean([snap(r, n)["task"]["success"] for r in reach]):>6.2f}' for n in (1, 2, 3, 5)))
for m in (1, 2, 3, 5): curve(f"A {m}x devices", list(A[m].values()))
for m in (2, 3, 5): curve(f"B {m}x filter", list(B[m].values()))

print("\nEstimation error at n=5 (Arm A): median relative lever-arm error; median absolute cross-capacitance error")
for m in (1, 2, 3, 5):
    R = list(A[m].values()); ae = [np.median(np.abs(np.array(S5(r)["err"])[2:4]) / np.array(r["truth"])[2:4]) for r in R]
    print(f"  {m}x: alpha rel err {np.median(ae):.3f}   C_cross abs err {np.median([abs(S5(r)['err'][4]) for r in R]):.4f}")

print("\nArm A: are reachable devices clustered in easy regions?  truth = [Ec1, Ec2, alpha1, alpha2, C_cross]")
for m in (1, 2, 3, 5):
    R = list(A[m].values()); T = np.array([r["truth"] for r in R]); re = np.array([r["task_ref"]["reachable"] for r in R])
    print(f"\n{m}x  N={len(R)} reachable={re.sum()} ({re.mean():.2f})")
    for i, nm in enumerate(["Ec1", "Ec2", "a1", "a2", "cc"]):
        a, b = T[re, i], T[~re, i]; p = mannwhitneyu(a, b).pvalue if len(b) > 2 else float("nan")
        print(f"  {nm:<4} reachable median {np.median(a):.3f}  unreachable median {np.median(b) if len(b) else float('nan'):.3f}  | all {np.median(T[:, i]):.3f}  Mann-Whitney p={p:.3g}")
    print("  reachable-subset mean shift (SDs of the full draw):", np.round((T[re].mean(0) - T.mean(0)) / T.std(0), 2))
    rr = np.array([r["task_ref"]["region_radius"] for r in R])[re]; s5 = np.array([float(S5(r)["task"]["success"]) for r in R])[re]
    q = np.quantile(rr, [1 / 3, 2 / 3]); bins = np.digitize(rr, q)
    print("  n=5 success by region-radius tercile:", [f"{s5[bins == k].mean():.2f}(n={(bins == k).sum()})" for k in range(3)], "cuts", np.round(q, 3))
