# src/gz_tuning/experiment/claim3_timing_table.py
"""Claim 3 timing table (claim3_timing_spec.json).  usage: python claim3_timing_table.py <dir_N40> <dir_N80> <warmup_seed> <seed_lo> <seed_hi>
Per N: median seconds per step by component in t-bins; log-log slope of the non-checkpoint step cost (acq+upd+res) against t with a cluster (seed) bootstrap CI; rejuvenation checkpoint cost by checkpoint t; amortised cost per run; predictions T1-T3."""
import glob, json, sys
import numpy as np
rng = np.random.default_rng(0); d40, d80, warm, lo, hi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); CK = [10, 20, 40, 60, 80, 100, 120]
def load(d): return {r["seed"]: r for r in (json.load(open(f)) for f in glob.glob(f"{d}/timing_seed*.json")) if lo <= r["seed"] <= hi and r["seed"] != warm}
def arr(R, key): return np.array([[s[key] for s in R[k]["steps"]] for k in sorted(R)])      # seeds x steps
def slope(y, t):  # log-log slope of the per-seed-median-free pooled step cost on t
    return np.polyfit(np.log(t), np.log(np.median(y, axis=0)), 1)[0]
out = {}
for N, d in ((40, d40), (80, d80)):
    R = load(d); S = sorted(R); acq, upd, res, rej = (arr(R, k) for k in ("acq", "upd", "res", "rej")); t = np.arange(1, acq.shape[1] + 1); ck = np.isin(t, CK)
    base = acq + upd + res; keep = ~ck; ns = len(S)
    print(f"\n=== N = {N}: {ns} timed seeds ({S[0]}-{S[-1]}), warm-up seed {warm} dropped")
    print("median s/step, non-checkpoint steps, by t-bin:   t-bin      acq     update  resample   total")
    for a, b in ((1, 10), (11, 30), (31, 60), (61, 90), (91, 120)):
        m = keep & (t >= a) & (t <= b); print(f"                                                 {a:3d}-{b:3d}  {np.median(acq[:, m]):8.3f} {np.median(upd[:, m]):8.3f} {np.median(res[:, m]):8.3f} {np.median(base[:, m]):8.3f}")
    sl = slope(base[:, keep], t[keep]); bs = [slope(base[rng.integers(0, ns, ns)][:, keep], t[keep]) for _ in range(2000)]; ci = np.percentile(bs, [2.5, 97.5])
    print(f"log-log slope of non-checkpoint step cost on t: {sl:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]")
    print("rejuvenation checkpoint cost (s), median [min,max over seeds]:  " + "  ".join(f"t={c}: {np.median(rej[:, c - 1]):.2f} [{rej[:, c - 1].min():.2f},{rej[:, c - 1].max():.2f}]" for c in CK))
    ratio = np.median(rej[:, 119]) / np.median(rej[:, 9]); tot = (base.sum(1) + rej.sum(1)); share = rej.sum(1) / tot
    print(f"checkpoint cost ratio t=120 / t=10: {ratio:.1f}   (linear in t would be 12)")
    print(f"amortised per run (acq+update+resample+rejuvenation): median {np.median(tot):.1f} s [IQR {np.percentile(tot, 25):.1f}, {np.percentile(tot, 75):.1f}];  rejuvenation share median {np.median(share):.2f};  mean s/step {np.median(tot) / 120:.3f}")
    out[N] = dict(slope=sl, ci=ci, ratio=ratio, tot=np.median(tot), totall=tot)
# paired ratio of per-run cost N80/N40 over seeds with a common seed list
common = sorted(set(load(d40)) & set(load(d80)))
a = np.array([sum(sum(s[k] for k in ("acq", "upd", "res", "rej")) for s in load(d40)[c]["steps"]) for c in common]); b = np.array([sum(sum(s[k] for k in ("acq", "upd", "res", "rej")) for s in load(d80)[c]["steps"]) for c in common])
rr = np.median(b / a); bb = [np.median((b / a)[rng.integers(0, len(a), len(a))]) for _ in range(2000)]; rci = np.percentile(bb, [2.5, 97.5])
print(f"\nper-run cost ratio N=80 / N=40 (paired by seed): {rr:.2f} [{rci[0]:.2f},{rci[1]:.2f}]")
T1 = all(abs(out[N]["slope"]) <= 0.3 and abs(out[N]["ci"]).max() <= 0.3 for N in out); T2 = all(out[N]["ratio"] >= 3 for N in out); T3 = 1.6 <= rr <= 2.6
print(f"\nPREDICTIONS  T1 (non-checkpoint step cost flat: slope and its 95% CI within +-0.3): {'held' if T1 else 'FAILED'};  T2 (checkpoint cost at t=120 >= 3x that at t=10): {'held' if T2 else 'FAILED'};  T3 (per-run cost ratio N=80/N=40 in [1.6, 2.6]): {'held' if T3 else 'FAILED'}")
