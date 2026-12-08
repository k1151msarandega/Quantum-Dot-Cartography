# src/gz_tuning/experiment/frontier_paired.py
"""Paired (same seed, same logged readings) comparison of the full filter with each SMC-only kernel at every checkpoint schedule k in {3,5,7,12,24}, n=120, seeds 2000-2059 (all truths).
Quantities (pre-registered in frontier_spec.json): paired difference SMC-only minus full of log2 m2 and of log2 nRMSE (median over seeds), of 'calibration distance' |log2(m2/4.35)| (two-sided, so conservative AND overconfident both count), and of mean 90% coverage over the five parameters.  95% CIs: bootstrap over seeds.
Positive log2 differences mean the SMC-only variant is WORSE (larger error / larger m2).  Whether the curves cross is reported, not assumed.   usage: python frontier_paired.py <abl_dir>"""
import glob, json, sys
import numpy as np
rng = np.random.default_rng(0); d = sys.argv[1]; KS = [3, 5, 7, 12, 24]; MED = 4.35
def load(v): return {json.load(open(f))["seed"]: json.load(open(f))["snaps"]["120"] for f in glob.glob(f"{d}/abl_{v}_seed*.json")}
def cov(s): return float((np.abs(np.array(s["err"]) / np.array(s["sigma"])) < 1.645).mean())
def boot(x, f=np.median, B=3000): x = np.asarray(x, float); b = [f(x[rng.integers(0, len(x), len(x))]) for _ in range(B)]; return f(x), np.percentile(b, [2.5, 97.5])
print("difference = SMC-only minus full, paired over seeds; log2 differences > 0 mean SMC-only is worse\n")
print(f"{'kernel':8s} {'k':>3s} {'n':>3s} | {'d log2 m2':>22s} | {'d log2 nRMSE':>22s} | {'d |log2(m2/4.35)|':>22s} | {'d coverage (mean)':>22s}")
for ker in ("smcfloor", "smcens"):
    for k in KS:
        F, S = load(f"full{k}"), load(f"{ker}{k}"); ss = sorted(set(F) & set(S))
        if len(ss) < 60: print(f"{ker:8s} {k:3d} {len(ss):3d} | incomplete"); continue
        a = lambda g: np.array([g(S[s]) - g(F[s]) for s in ss])
        r = [boot(a(lambda x: np.log2(max(x["m2"], 1e-9)))), boot(a(lambda x: np.log2(x["nrmse"]))), boot(a(lambda x: abs(np.log2(max(x["m2"], 1e-9) / MED)))), boot(a(cov), np.mean)]
        print(f"{ker:8s} {k:3d} {len(ss):3d} | " + " | ".join(f"{v:+7.2f} [{c[0]:+.2f},{c[1]:+.2f}]" for v, c in r))
