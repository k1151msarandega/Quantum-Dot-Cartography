# src/gz_tuning/experiment/offsets_ref.py
"""Exact (tempered-SMC, many particles, exact likelihood) reference posterior over (theta, o) = (E_c1, E_c2, a1, a2, C_cross, o_1..o_4) for the readings of one run; prior on o is N(0, s0^2 I).
Compares with the filter's final belief stored in the same file.   usage: python offsets_ref.py <result.json> <mag> [M=800] [sampler seed=0] [s0=2]"""
import json, sys, numpy as np
import ref_sampler as RS
import offsets_remedy as OR
f = sys.argv[1]; mag = float(sys.argv[2]); M = int(sys.argv[3]) if len(sys.argv) > 3 else 800; sd_ = int(sys.argv[4]) if len(sys.argv) > 4 else 0; s0 = float(sys.argv[5]) if len(sys.argv) > 5 else 2.0
r = json.load(open(f)); seed = int(r["seed"]); th_true = np.array(r["truth"]); o_true = mag * np.random.default_rng(555_000 + seed).choice([-1.0, 1.0], size=4)
arm = list(r["arm_logs"])[0]; vgs = np.array([v for v, _ in r["arm_logs"][arm]], float); ys = np.array([y for _, y in r["arm_logs"][arm]], float)
rng = np.random.default_rng(sd_); scale = 2.0
th = RS.prior_sample(M, scale, rng); o = s0 * rng.standard_normal((M, 4)); ll = OR._ll(th, o, vgs, ys, 100.0, 0.05)
lpri = RS.prior_logpdf(th, scale) - 0.5 * ((o / s0) ** 2).sum(1); beta = 0.0; steps = 0; step_scale = 0.5
_, sdp, _ = RS.prior_spec(scale); floor = np.diag((1e-6 * np.array([*sdp, 0.04 * scale, *([s0] * 4)])) ** 2); D = 9
def essf(b):
    w = (b - beta) * ll; w = np.exp(w - w.max()); return w.sum() ** 2 / (w ** 2).sum()
while beta < 1.0:
    lo, hi = beta, 1.0
    if essf(1.0) >= 0.7 * M: nb = 1.0
    else:
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if essf(mid) >= 0.7 * M: lo = mid
            else: hi = mid
        nb = lo if lo > beta else min(beta + 1e-7, 1.0)
    w = (nb - beta) * ll; w = np.exp(w - w.max()); w /= w.sum(); beta = nb; idx = rng.choice(M, M, p=w); th, o, ll, lpri = th[idx], o[idx], ll[idx], lpri[idx]
    X = np.hstack([th, o]); moved = np.zeros(M, bool); sw = 0; cov = np.cov(X.T) + floor
    while sw < 60 and (sw < 6 or moved.mean() < 0.9):
        L = np.linalg.cholesky((2.38 ** 2 / D) * step_scale * cov); P = X + rng.standard_normal((M, D)) @ L.T; tp, op = P[:, :5], P[:, 5:]
        lp2 = RS.prior_logpdf(tp, scale) - 0.5 * ((op / s0) ** 2).sum(1); okp = np.isfinite(lp2) & (tp[:, 4] > 0) & (tp[:, :4] > 0).all(axis=1)
        ll2 = np.full(M, -np.inf); ll2[okp] = OR._ll(tp[okp], op[okp], vgs, ys, 100.0, 0.05)
        a = (np.log(rng.random(M)) < beta * (ll2 - ll) + (lp2 - lpri)) & np.isfinite(ll2); X[a], ll[a], lpri[a] = P[a], ll2[a], lp2[a]; moved |= a; sw += 1
        step_scale *= float(np.exp(np.clip(a.mean() - 0.25, -0.5, 0.5)))
        if sw % 8 == 0: cov = np.cov(X.T) + floor
    th, o = X[:, :5].copy(), X[:, 5:].copy(); steps += 1
    print(f"  step {steps} beta {beta:.3g} sweeps {sw} acc {a.mean():.2f} unique {len(np.unique(o[:, 0]))}", flush=True)
q = lambda x: np.percentile(x, [5, 50, 95], axis=0)
print(f"\nseed {seed}  M={M}  sampler seed {sd_}  prior sd(o) {s0}\ntrue offsets {o_true.tolist()}")
print("posterior o  mean", np.round(o.mean(0), 2).tolist(), " sd", np.round(o.std(0), 2).tolist()); print("   5/50/95%  ", np.round(q(o), 2).tolist())
print("   truth inside 90% interval:", [bool(q(o)[0, g] <= o_true[g] <= q(o)[2, g]) for g in range(4)])
nm = ["E_c1", "E_c2", "a1", "a2", "C_cross"]; print("posterior theta mean", np.round(th.mean(0), 4).tolist(), "sd", np.round(th.std(0), 4).tolist(), "\ntruth theta", np.round(th_true, 4).tolist(), " truth inside 90%:", [bool(q(th)[0, i] <= th_true[i] <= q(th)[2, i]) for i in range(5)])
print("fraction of posterior with |o_1|>2 or |o_2|>2:", float(np.mean((np.abs(o[:, 0]) > 2) | (np.abs(o[:, 1]) > 2))), "  modes check: sd of sign(o1):", float(np.sign(o[:, 0]).std()))
last = r["arms"][arm][-1]; print("filter final belief off_mean", np.round(last["off_mean"], 2).tolist(), "off_sd", np.round(last["off_sd"], 2).tolist(), " nRMSE", round(last["nrmse"], 3), "m2", round(last["m2"], 1))
np.save(f.replace(".json", f"_refpost_s{sd_}.npy"), np.hstack([th, o]))
