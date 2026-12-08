# src/gz_tuning/experiment/loop_table.py
"""In-loop rejuvenation vs the stored plain filter (same truths, active arm, N=40, 2x, no Phase 0): tails (m2>45), trimmed/median m2, nRMSE, paired Wilcoxon on log m2 and nRMSE,
task success / median margin at n=120 (reachable truths, plug-in rule stored in the run), 90% marginal coverage proxy = share of seeds with PIT-based in-interval not computed here.
usage: python loop_table.py <plain_dir> <rejuv_dir>"""
import glob, json, sys
import numpy as np
from scipy.stats import wilcoxon
ld = lambda d: {json.load(open(f))["seed"]: json.load(open(f)) for f in glob.glob(f"{d}/claim1_samp_utB_seed*.json")}
P, R = ld(sys.argv[1]), ld(sys.argv[2]); seeds = sorted(set(P) & set(R)); print(len(seeds), "paired seeds")
snap = lambda r, n: next(x for x in r["arms"]["active"] if x["n"] == n)
for n in (20, 40, 80, 120):
    a = np.array([snap(P[s], n)["m2"] for s in seeds]); b = np.array([snap(R[s], n)["m2"] for s in seeds]); na = np.array([snap(P[s], n)["nrmse"] for s in seeds]); nb = np.array([snap(R[s], n)["nrmse"] for s in seeds])
    tm = lambda x: x[x <= 45].mean()
    print(f"n={n}: plain tails {int((a>45).sum())} trimmed {tm(a):.1f} median {np.median(a):.1f} nRMSE {na.mean():.3f} | rejuv tails {int((b>45).sum())} trimmed {tm(b):.1f} median {np.median(b):.1f} nRMSE {nb.mean():.3f} | Wilcoxon log m2 p={wilcoxon(np.log(a), np.log(b)).pvalue:.3f}, nRMSE p={wilcoxon(na, nb).pvalue:.3f}")
rs = [s for s in seeds if P[s]["task_ref"]["reachable"]]
for n in (5, 20, 40, 120):
    out = []
    for nm, D in (("plain", P), ("rejuv", R)):
        t = [snap(D[s], n).get("task") for s in rs]; t = [x for x in t if x and "success" in x]
        out.append(f"{nm} success {np.mean([x['success'] for x in t]):.2f} median margin {np.nanmedian([x['margin'] for x in t]):.2f} (n_seeds {len(t)})")
    print(f"task n={n}, {len(rs)} reachable: " + " | ".join(out))
print("tail seeds plain:", [s for s in seeds if snap(P[s], 120)["m2"] > 45], " rejuv:", [s for s in seeds if snap(R[s], 120)["m2"] > 45])
