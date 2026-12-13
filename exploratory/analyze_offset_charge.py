"""EXPLORATORY (not pre-registered). Paired offset-charge (q0) sensitivity.
usage: python analyze_offset_charge.py <q0=0 baseline dir (= A_m1)> <dir holding q10, q25, q50> [max_seed]
  max_seed=2059 reproduces the first 60-seed analysis' device set; default uses every seed present in all directories (2000-2199).
Pairing: identical truths (rng 10000+seed) and seeds across q0=0 and each level.  Box handling: agent commands stay clipped to [0,25]; the effective voltage v+o is not
clipped.  We report how often v+o / v*+o leave [0,25], and a box-fair subset ('attainable': the target polytope intersects the shifted box [o, 25+o])."""
import itertools, sys
import numpy as np
from scipy.optimize import linprog
import _setup
from _setup import load_runs, task, boot, VMAX
import task_success as ts
from particle_init import CouplingStratum, SharedPriorSpec, sample_prior_truth
S = 2.0
def truth_params(seed):
    sp = SharedPriorSpec(mean={"E_c1": 2.0, "E_c2": 2.0, "alpha1": 0.06, "alpha2": 0.06}, std={"E_c1": 0.3 * S, "E_c2": 0.3 * S, "alpha1": 0.015 * S, "alpha2": 0.015 * S})
    strata = [CouplingStratum(0.0, 0.01 * S, 0.34), CouplingStratum(0.05, 0.02 * S, 0.33), CouplingStratum(0.12, 0.03 * S, 0.33)]
    return sample_prior_truth(sp, strata, E_cm_intra1=0.3, E_cm_intra2=0.3, rng=np.random.default_rng(10_000 + seed))[1]
def attainable(seed, o):
    """Is there v* in [0,VMAX]^4 giving (1,1,1,1) on the true device at v*+o?  (LP over the effective voltage)."""
    tg = ts.DeviceGeometry(truth_params(seed), VMAX); t = np.ones(4); M = tg.cinv; rows, rhs = [], []
    for d in itertools.product((-1, 0, 1), repeat=4):
        d = np.array(d, float)
        if not d.any(): continue
        k = t + d
        if (k < 0).any(): continue
        rows.append(2.0 * (t - k) @ M); rhs.append(t @ M @ t - k @ M @ k)
    A = np.array(rows) @ tg.cgd; b = np.array(rhs)
    return linprog(np.zeros(4), A_ub=-A, b_ub=-b, bounds=[(o[i], VMAX + o[i]) for i in range(4)], method="highs").status == 0
base = load_runs(sys.argv[1]); root = sys.argv[2]; H = (0.1, 0.25, 0.5)
L = {h: load_runs(f"{root}/q{int(round(h * 100))}") for h in H}
seeds = sorted(set(base).intersection(*[set(L[h]) for h in H]))
if len(sys.argv) > 3: seeds = [s for s in seeds if s <= int(sys.argv[3])]
reach = [s for s in seeds if base[s]["task_ref"]["reachable"]]
print(f"paired seeds {len(seeds)}; reachable at q0=0 (box [0,25]): {len(reach)}")
att = {h: [s for s in seeds if attainable(s, np.array(L[h][s]["arms"]["active"][0]["task"]["offset_v"]))] for h in H}
for h in H: print(f"  q0 half-width {h}: attainable under shifted box: {len(att[h])}/{len(seeds)}; reachable AND attainable: {len(set(att[h]) & set(reach))}")
NS = (0, 1, 2, 3, 5)
for label, subset in (("A. reachable at q0=0 (primary exploratory analysis)", lambda h: reach), ("B. attainable under the shifted box (box-fair subset)", lambda h: att[h])):
    print(f"\n{label}\nsuccess rate [95% CI]; paired change vs q0=0 on the same devices [95% CI]")
    print(f'{"q0 half":<9}{"N":>4}' + "".join(f'{"n=" + str(n):>34}' for n in NS))
    for h in H:
        ss = subset(h); row = f"{h:<9}{len(ss):>4}"
        for n in NS:
            r = boot([task(L[h][s], n)["success"] for s in ss]); d = boot([float(task(L[h][s], n)["success"]) - float(task(base[s], n)["success"]) for s in ss])
            row += f"  {r[0]:.2f} [{r[1]:.2f},{r[2]:.2f}] d={d[0]:+.2f} [{d[1]:+.2f},{d[2]:+.2f}]"
        print(row)
    print(f'{"0":<9}{len(reach):>4}' + "".join(f'  {boot([task(base[s], n)["success"] for s in reach])[0]:.2f}{"":>31}' for n in NS))
print("\nBox exposure of the effective voltages (all paired seeds, n<=5 readings; reachable seeds for v*):")
for h in H:
    out = []; fs = []; ok = []
    for s in seeds:
        o = np.array(task(L[h][s], 5)["offset_v"]); v = np.array([x[0] for x in L[h][s]["arm_logs"]["active"]]) + o
        out.append(((v < 0) | (v > VMAX)).any(1).mean())
        if s in reach:
            vs = np.array(task(L[h][s], 5)["v_star"]) + o; fs.append(bool(((vs < 0) | (vs > VMAX)).any())); ok.append(task(L[h][s], 5)["success"])
    fs = np.array(fs); ok = np.array(ok)
    print(f"  q0 +-{h}: readings with v+o outside [0,25]^4: {np.mean(out):.2f} | v*+o outside box at n=5: {fs.mean():.2f} of reachable; success if outside {ok[fs].mean() if fs.any() else float('nan'):.2f} (n={fs.sum()}), inside {ok[~fs].mean():.2f} (n={(~fs).sum()})")
