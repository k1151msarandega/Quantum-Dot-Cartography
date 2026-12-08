# src/gz_tuning/experiment/abl_table.py
"""Summary of ablation_replay.py output (same logged readings for every variant).  Per n: tails, trimmed / median m2, mean nRMSE for each variant, and PAIRED differences vs a reference variant with
95% cluster-bootstrap CIs (nRMSE difference; log2 of trimmed-comparable m2 ratio = median of per-seed log2 m2 ratio) and the pre-registered equivalence verdict
(nRMSE CI within +-0.01 and log2 m2 CI within +-0.5).  Also task success / median margin, the collapse diagnostic (distinct particles and ESS before each move) and cost (moves, seconds).
usage: python abl_table.py <abl_dir> [ref=full7]"""
import glob, json, sys
import numpy as np
d = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else "full7"; rng = np.random.default_rng(0)
R = {}
for f in glob.glob(f"{d}/abl_*_seed*.json"):
    x = json.load(open(f)); R.setdefault(x["variant"], {})[x["seed"]] = x
V = [v for v in ("full7", "full24", "smcfloor7", "smcfloor24", "smcens7", "smcens24") if v in R]; seeds = sorted(set.intersection(*[set(R[v]) for v in V])); print(len(seeds), "seeds;", V)
def boot(a, f=np.mean, B=4000): a = np.asarray(a, float); b = [f(a[rng.integers(0, len(a), len(a))]) for _ in range(B)]; return f(a), np.percentile(b, [2.5, 97.5])
for n in ("20", "40", "80", "120"):
    print(f"n={n}")
    for v in V:
        m2 = np.array([R[v][s]["snaps"][n]["m2"] for s in seeds]); nr = np.array([R[v][s]["snaps"][n]["nrmse"] for s in seeds]); line = f"  {v:11s} tails {int((m2>45).sum()):2d} trimmed m2 {m2[m2<=45].mean() if (m2<=45).any() else float('nan'):6.1f} median {np.median(m2):7.1f} nRMSE {nr.mean():.3f}"
        if v != ref and n in ("40", "80", "120"):
            m0 = np.array([R[ref][s]["snaps"][n]["m2"] for s in seeds]); n0 = np.array([R[ref][s]["snaps"][n]["nrmse"] for s in seeds])
            dn, cn = boot(nr - n0); dm, cm = boot(np.log2(m2 / m0), np.median)
            eq = (cn[0] > -0.01 and cn[1] < 0.01) and (cm[0] > -0.5 and cm[1] < 0.5)
            line += f" || vs {ref}: dnRMSE {dn:+.3f} [{cn[0]:+.3f},{cn[1]:+.3f}] | median log2 m2 ratio {dm:+.2f} [{cm[0]:+.2f},{cm[1]:+.2f}] | equivalence margins met: {eq}"
        print(line)
rs = [s for s in seeds if R[ref][s]["reachable"]]
for n in ("5", "20", "120"):
    print(f"task n={n} ({len(rs)} reachable) success/median margin: " + " | ".join(f"{v} {np.mean([R[v][s]['snaps'][n]['task']['success'] for s in rs]):.2f}/{np.nanmedian([R[v][s]['snaps'][n]['task']['margin'] for s in rs]):.2f}" for v in V))
print("collapse diagnostic before each move (mean over seeds of the per-run minimum, and at n=60 / n=100):")
for v in V:
    dg = [R[v][s]["diag"] for s in seeds]
    at = lambda n, k: np.mean([x[k] for g in dg for x in g if x["n"] == n]) if any(x["n"] == n for g in dg for x in g) else float("nan")
    print(f"  {v:11s} min distinct {np.mean([min(x['distinct'] for x in g) for g in dg]):5.1f} | min ESS {np.mean([min(x['ess'] for x in g) for g in dg]):5.1f} | distinct@60 {at(60,'distinct'):.1f} ESS@60 {at(60,'ess'):.1f} | distinct@100 {at(100,'distinct'):.1f} ESS@100 {at(100,'ess'):.1f}")
print("cost (CONTENDED: two processes shared 2 cores; use time_variants.py for the idle-machine timing):")
for v in V:
    n_mv = len(R[v][seeds[0]]["accept"]); units = sum(x["n"] for x in R[v][seeds[0]]["diag"])
    print(f"  {v:11s} moves {n_mv:2d} history-units {units:5d} | move seconds {np.mean([R[v][s]['sec_moves'] for s in seeds]):5.1f} total {np.mean([R[v][s]['sec_total'] for s in seeds]):5.1f}")
