# src/gz_tuning/experiment/ablation_replay.py
"""Pre-registered ablation, INFERENCE ONLY: every variant replays the SAME logged readings (the full filter's active arm of <result_dir>, so acquisition is identical by construction).
Variants   full7 / full24     : per-particle Kalman + unscented layer, moves at the 7-checkpoint schedule (10,20,40,60,80,100,120) / every 5 readings
           smcfloor7 / 24     : no Kalman layer (Sigma pinned to a 1e-4 prior-SD floor), floor-width cloud after each move
           smcens7 / 24       : no Kalman layer, regularised-PF ensemble resampling kernel (Silverman bandwidth on the weighted cloud) after each move/resample
Before every move it records the weight ESS, the number of distinct particles (uninformative: floor jitter keeps them distinct) and the cloud spread in prior-SD units (log10 mean SD, log10 volume): a collapsed cloud has a tiny spread.  Task snapshots at n=5,20,120, calibration at n=5,10,20,40,80,120.
usage: python ablation_replay.py <result_dir> <seeds lo-hi> <out_dir> <variant,variant,...>      (run from the experiment directory)"""
import dataclasses, json, os, sys, time
import numpy as np
import claim1_rmse as C
import rejuvenation as RJ

d, seeds, out, variants = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
lo, hi = [int(x) for x in seeds.split("-")]
C.RESAMPLE_RULE, C.TRUTH_MODE, C.INIT, C.CHANNEL, C.N_PARTICLES = "tempered", "prior", "matched", "sampled", 40
C.PRIOR_SCALE, C.SWEEP_POINTS, C.N_STEPS, C.BATCHED = 2.0, 0, 120, True; C.VG_RANGE = (0.0, 1.5 / 0.06)
CK7 = [10, 20, 40, 60, 80, 100, 120]; CK24 = list(range(5, 121, 5)); os.makedirs(out, exist_ok=True)
SPEC = {"full7": (False, "legacy", CK7), "full24": (False, "legacy", CK24), "smcfloor7": (True, "legacy", CK7), "smcfloor24": (True, "legacy", CK24),
        "smcens7": (True, "ensemble", CK7), "smcens24": (True, "ensemble", CK24)}
# frontier extension (pre-registered 2026-11-06 in frontier_spec.json): uniformly spaced schedules with 3, 5 and 12 checkpoints (every 40, 24 and 10 readings, the last at n=120); the 7-checkpoint schedule is the frozen non-uniform one, 24 is every 5
CKX = {3: [40, 80, 120], 5: [24, 48, 72, 96, 120], 12: list(range(10, 121, 10))}
for _k, _ck in CKX.items():
    SPEC.update({f"full{_k}": (False, "legacy", _ck), f"smcfloor{_k}": (True, "legacy", _ck), f"smcens{_k}": (True, "ensemble", _ck)})

for seed in range(lo, hi + 1):
    r = json.load(open(f"{d}/claim1_samp_utB_seed{seed}.json")); log = r["arm_logs"]["active"]
    vgs_all = np.array([l[0] for l in log]); ys_all = np.array([l[1] for l in log])
    for v in variants:
        fn = os.path.join(out, f"abl_{v}_seed{seed}.json")
        if os.path.exists(fn): continue
        koff, kernel, chk = SPEC[v]; C.KALMAN_OFF = koff; t0 = time.time(); t_move = 0.0
        C.set_truth(seed); rng = np.random.default_rng(seed); opts = dataclasses.replace(C.OPTION_SETS["samp_utB"], resample_kernel=kernel)
        pf = C.build_pf(rng, opts); R = C.GaussianReadoutNoise(0.05).R_matrix(); snaps = {}; diag = []; accs = []
        if koff: C.pin_sigma(pf)
        for n in range(1, len(log) + 1):
            pf.update(ys_all[n - 1], vgs_all[n - 1], R, T=C.T, envs=None, target_ess_frac=0.5)
            if koff: C.pin_sigma(pf)
            if C.should_resample(pf): pf.resample(rng, mu_jitter_scale=0.1)
            if n in chk:
                w = np.array([p.weight for p in pf.particles]); w /= w.sum(); mus = np.stack([p.kalman.mu for p in pf.particles])
                cw = np.cov(mus.T, aweights=w)
                sdp = np.array([0.5895, 0.5816, 0.0283, 0.028, 0.059])                    # spread of the cloud before the move, in prior-SD units (collapse = tiny)
                diag.append({"n": n, "ess": float(1 / np.sum(w ** 2)), "distinct": int(len(np.unique(np.round(mus, 10), axis=0))),
                             "log10_cloud_sd": float(np.mean(np.log10(np.sqrt(np.diag(cw)) / sdp))), "log10_vol": float(np.linalg.slogdet(cw / np.outer(sdp, sdp) + 1e-30 * np.eye(5))[1] / np.log(10))})
                tm = time.time(); a, nrev = RJ.rejuvenate(pf, vgs_all[:n], ys_all[:n], rng, scale_prior=2.0, sweeps=24, kalman_off=koff); t_move += time.time() - tm; accs.append(a)
            if n in (5, 10, 20, 40, 80, 120):
                s = C.snapshot(pf, n); snaps[str(n)] = {k: s[k] for k in ("m2", "nrmse", "err", "sigma", "ess")}
                if n in (5, 20, 120): snaps[str(n)]["task"] = C.task_snapshot(pf, n)
        res = {"seed": seed, "variant": v, "truth": r["truth"], "reachable": r["task_ref"]["reachable"], "snaps": snaps, "diag": diag, "accept": accs, "sec_total": time.time() - t0, "sec_moves": t_move}
        json.dump(res, open(fn, "w"))
        print(f"[seed {seed} {v}] m2@120 {snaps['120']['m2']:8.1f} nrmse {snaps['120']['nrmse']:.3f} min distinct before move {min(x['distinct'] for x in diag)} ({res['sec_total']:.0f}s, moves {t_move:.0f}s)", flush=True)
