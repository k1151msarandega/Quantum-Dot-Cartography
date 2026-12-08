# src/gz_tuning/experiment/ref_compare.py
"""Filter belief vs the exact posterior (ref_sampler.smc_posterior) on the SAME stored readings.  Resumable; one json per seed.
usage: python ref_compare.py <result_dir> <seeds comma list | lo-hi> <out_dir> [M=1000] [arm=active] [n_readings=all]
Per seed: reference posterior mean/SD, PIT of the truth under the reference posterior (SBC check of the sampler + generator),
m2 of the truth under the reference posterior, the filter's own PIT/m2 (stored), the filter's z-distance to the reference mean
(filter_mean - ref_mean)/ref_sd, and the ratio of filter SD to reference SD per parameter (< 1 = filter overconfident)."""
import json, os, sys, time
import numpy as np
import ref_sampler as RS

d, seeds, out = sys.argv[1], sys.argv[2], sys.argv[3]
M = int(sys.argv[4]) if len(sys.argv) > 4 else 1000; arm = sys.argv[5] if len(sys.argv) > 5 else "active"; nread = int(sys.argv[6]) if len(sys.argv) > 6 else None
seeds = list(range(int(seeds.split("-")[0]), int(seeds.split("-")[1]) + 1)) if "-" in seeds else [int(x) for x in seeds.split(",")]
os.makedirs(out, exist_ok=True)
for seed in seeds:
    fn = os.path.join(out, f"ref_seed{seed}.json")
    if os.path.exists(fn): continue
    r = json.load(open(f"{d}/claim1_samp_utB_seed{seed}.json")); t0 = time.time()
    log = r["coarse_log"] + r["arm_logs"][arm]; log = log[:nread] if nread else log
    vgs = np.array([l[0] for l in log]); ys = np.array([l[1] for l in log]); truth = np.array(r["truth"]); scale = r["meta"]["prior_scale"]
    th, info = RS.smc_posterior(vgs, ys, scale=scale, M=M, seed=seed)
    mu, sd = th.mean(0), th.std(0); cov = np.cov(th.T) + 1e-14 * np.eye(5); e = truth - mu
    ev, U = np.linalg.eigh(cov); m2 = float(np.sum((U.T @ e) ** 2 / np.maximum(ev, 1e-14)))
    pit = (th < truth[None, :]).mean(0)
    f = r["arms"][arm][-1] if not nread else next(s for s in r["arms"][arm] if s["n"] == r["n_coarse"] + nread)
    f_mu = truth + np.array(f["err"]); f_sd = np.array(f["sigma"])
    res = {"seed": seed, "n_readings": len(log), "M": M, "info": info, "truth": truth.tolist(), "ref_mean": mu.tolist(), "ref_sd": sd.tolist(), "ref_pit": pit.tolist(), "ref_m2": m2,
           "filter_m2": f["m2"], "filter_pit": f["pit"], "filter_mean": f_mu.tolist(), "filter_sd": f_sd.tolist(), "z_filter_vs_ref": ((f_mu - mu) / sd).tolist(),
           "sd_ratio_filter_over_ref": (f_sd / sd).tolist(), "seconds": time.time() - t0}
    json.dump(res, open(fn, "w"))
    print(f"[seed {seed}] ref m2 {m2:8.1f} | filter m2 {f['m2']:8.1f} | ref PIT {np.round(pit, 2)} | z(filter-ref) {np.round(res['z_filter_vs_ref'], 1)} | sd ratio {np.round(res['sd_ratio_filter_over_ref'], 2)} | {info['steps']} steps, acc {info['accept_mean']:.2f}, {time.time()-t0:.0f}s", flush=True)
