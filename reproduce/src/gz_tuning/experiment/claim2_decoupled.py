# src/gz_tuning/experiment/claim2_decoupled.py
"""Claim 2 (pre-registered spec, see claim2_spec.json): does modelling the inter-DQD coupling C_cross matter?  Coupling sweep with paired seeds.
JOINT arm     : the frozen filter (samp_utB, N=40, 7 rejuvenation checkpoints) on truths whose C_cross is FIXED to the level (other four parameters drawn from the benchmark prior).
DECOUPLED arm : two independent single-DQD filters A and B, everything but the coupling treatment matched to the joint filter: same unscented/EKF machinery and shrink geometry, same noise model, same N per filter (40),
                same acquisition (BALD + FIM two-dial argmax over 20 candidates), same rejuvenation schedule with the exact likelihood.  Filter A tracks (E_c1, alpha1) only, filter B (E_c2, alpha2) only: the other DQD's
                parameters are pinned (prior mean) and C_cross is pinned to 0.  Because the device's gate matrix is diagonal, a C_cross=0 model decouples EXACTLY into two 2-dot devices, so the 4-dot machinery with pinned
                parameters IS the 2-dot model (no frozen file is changed).  Each filter sees only its own two dots (the other two readings get variance 1e6), so the other DQD's charge appears as an unmodelled shift.
                Mode parallel (primary): every step both filters choose their own two gate voltages; one 4-D reading per step (the joint filter's budget).
                Mode bg (sensitivity): steps alternate between A and B choosing; the other DQD's gates are held at the mid-range background (12.5).
Scoring       : same truths; plug-in at the point estimate v* (concatenation of the two filters' choices = plug-in on theta_hat=(E_c1 from A, E_c2 from B, alpha1, alpha2, C_cross=0)) and the Bayes decision under the product belief.
usage: python claim2_decoupled.py <arm joint|dec|dec_bg> <level> <seeds lo-hi> <out_dir>           (run from the experiment directory)"""
import json, os, sys, time
from types import SimpleNamespace as NS
import numpy as np
import claim1_rmse as C
import ref_sampler as RS
import task_success as TS
from candidate_search import select_next_measurement
from kalman import vector_to_params
from qarray_env import QArrayEnv, InfeasibleDeviceParamsError

arm, level, seeds_s, out = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
lo, hi = [int(x) for x in seeds_s.split("-")]
CK7 = [10, 20, 40, 60, 80, 100, 120]; SNAP = [1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 60, 80, 96, 120]; LAMBDA = 0.25; SWEEPS = 24; BG = 12.5
C.RESAMPLE_RULE, C.TRUTH_MODE, C.INIT, C.CHANNEL, C.N_PARTICLES = "tempered", "prior", "matched", "sampled", 40
C.PRIOR_SCALE, C.SWEEP_POINTS, C.N_STEPS, C.BATCHED = 2.0, 0, 120, True; C.VG_RANGE = (0.0, 1.5 / 0.06); C.REJUV = CK7; C.REJUV_SWEEPS = 24; SC = 2.0
SD4 = np.array([0.5895, 0.5816, 0.0283, 0.028])          # prior SDs of E_c1, E_c2, alpha1, alpha2 (nRMSE units used throughout)
os.makedirs(out, exist_ok=True)

_orig_set_truth = C.set_truth
def set_truth_level(seed):
    """Benchmark truth for this seed with C_cross replaced by the level (raises if the simulator cannot build that device)."""
    _orig_set_truth(seed)
    gt = C.GROUND_TRUTH.replace(cross_capacitance=float(level)); QArrayEnv(gt)
    v = np.array(C.TRUE_VEC, float); v[4] = level; C.GROUND_TRUTH, C.TRUE_VEC = gt, v

# ------------------------------------------------------------------ decoupled machinery
KEEP = {"A": [0, 2], "B": [1, 3]}
def pinned_values():
    m = np.asarray(C.prior_stats()[1], float).copy(); m[4] = 0.0; return m           # pinned: other DQD at the prior mean, C_cross = 0
def pin(pf, which):
    keep = KEEP[which]; pv = pinned_values(); pinned = [j for j in range(5) if j not in keep]
    for p in pf.particles:
        mu = np.array(p.kalman.mu, float); mu[pinned] = pv[pinned]; S = np.array(p.kalman.Sigma, float)
        S[np.ix_(pinned, range(5))] = 0.0; S[np.ix_(range(5), pinned)] = 0.0
        for j in pinned: S[j, j] = 1e-12
        p.kalman.mu, p.kalman.Sigma = mu, 0.5 * (S + S.T)
def repair(pf, seed, which):
    """Pinning the other DQD / C_cross can leave a particle the simulator cannot build (the benchmark prior is truncated to buildable devices).  Replace such particles by copies of
    randomly chosen buildable ones (own rng stream, so seeds with no unbuildable particle are bit-identical to before this repair existed).  Returns the number replaced."""
    bad = []
    for k, p in enumerate(pf.particles):
        try: QArrayEnv(p.kalman.params)
        except Exception: bad.append(k)
    if bad:
        good = [k for k in range(len(pf.particles)) if k not in bad]; r = np.random.default_rng(seed + 777_000 + (0 if which == "A" else 1))
        for k in bad:
            src = pf.particles[int(r.choice(good))].kalman; pf.particles[k].kalman.mu = src.mu.copy(); pf.particles[k].kalman.Sigma = src.Sigma.copy()
    return len(bad)
def make_filter(which, rng, seed=0):
    pf = C.build_pf(rng, C.OPTION_SETS["samp_utB"]); pin(pf, which); n_rep = repair(pf, seed, which); return pf, n_rep

def rejuvenate_dec(pf, which, vgs, ys, rng):
    """Same move step as rejuvenation.rejuvenate, restricted to the filter's own two parameters (the pinned ones never move)."""
    keep = KEEP[which]; w = np.array([p.weight for p in pf.particles], float); w /= w.sum(); M = len(w)
    idx = rng.choice(M, M, p=w); th = np.empty((M, 5)); mu0 = np.stack([pf.particles[i].kalman.mu.copy() for i in idx])
    for k, i in enumerate(idx):
        try: th[k] = rng.multivariate_normal(pf.particles[i].kalman.mu, pf.particles[i].kalman.Sigma)
        except Exception: th[k] = mu0[k]
    pv = pinned_values(); pinned = [j for j in range(5) if j not in keep]; th[:, pinned] = pv[pinned]
    good = np.isfinite(RS.prior_logpdf(th, SC)) & (th[:, 4:5].ravel() >= 0) & (th[:, :4] > 0).all(axis=1); th = np.where(good[:, None], th, mu0)
    ll = RS.loglik(th, vgs, ys); lpri = RS.prior_logpdf(th, SC); scale = 0.5
    _, sdp, _ = RS.prior_spec(SC); glob_sd = np.array([*sdp, 0.04 * SC])
    for sw in range(SWEEPS):
        if sw % 2 == 0:
            sub = np.cov(th[:, keep].T) + np.diag((1e-6 * glob_sd[keep]) ** 2); L = np.linalg.cholesky((2.38 ** 2 / len(keep)) * scale * sub)
            step = np.zeros((M, 5)); step[:, keep] = rng.standard_normal((M, len(keep))) @ L.T
        else:
            step = np.zeros((M, 5)); step[:, keep] = 0.15 * glob_sd[keep] * rng.standard_normal((M, len(keep)))
        prop = th + step; lp2 = RS.prior_logpdf(prop, SC); ok = np.isfinite(lp2) & (prop[:, :4] > 0).all(axis=1)
        ll2 = RS.loglik(prop, vgs, ys); ll2[~ok] = -np.inf
        a = (np.log(rng.random(M)) < (ll2 - ll) + (lp2 - lpri)) & np.isfinite(ll2); th[a], ll[a], lpri[a] = prop[a], ll2[a], lp2[a]
        if sw % 2 == 0: scale *= float(np.exp(np.clip(a.mean() - 0.25, -0.5, 0.5)))
    cov = np.zeros((5, 5)); cov[np.ix_(keep, keep)] = LAMBDA * (np.cov(th[:, keep].T) + np.diag((1e-6 * glob_sd[keep]) ** 2))
    for j in pinned: cov[j, j] = 1e-12
    for k, p in enumerate(pf.particles):
        p.kalman.mu = th[k].copy(); p.kalman.Sigma = cov.copy(); p.weight = 1.0 / M
        try: QArrayEnv(p.kalman.params)
        except Exception: p.kalman.mu = mu0[k].copy()

def theta_belief(thetas):
    return NS(particles=[NS(weight=1.0 / len(thetas), kalman=NS(params=vector_to_params(np.asarray(t, float), E_cm_intra1=0.3, E_cm_intra2=0.3))) for t in thetas])
def task(thetas, tag):
    try: return TS.evaluate_task(theta_belief(thetas), C.GROUND_TRUTH, T=C.T, vg_max=C.VG_RANGE[1], rng=np.random.default_rng(777_000 + tag))
    except Exception as e: return {"success": False, "margin": float("nan"), "error": repr(e)}

def dec_snapshot(pfA, pfB, n, rng):
    tv = C.TRUE_VEC; muA, muB = pfA.weighted_mean_mu(), pfB.weighted_mean_mu(); covA, covB = pfA.mixture_covariance()[np.ix_(KEEP["A"], KEEP["A"])], pfB.mixture_covariance()[np.ix_(KEEP["B"], KEEP["B"])]
    th_hat = np.array([muA[0], muB[1], muA[2], muB[3], 0.0]); err4 = th_hat[:4] - tv[:4]
    eA, eB = err4[[0, 2]], err4[[1, 3]]; m2 = float(eA @ np.linalg.solve(covA + 1e-14 * np.eye(2), eA) + eB @ np.linalg.solve(covB + 1e-14 * np.eye(2), eB))
    pitA, pitB = C.pit_values(pfA, tv), C.pit_values(pfB, tv); pit = [pitA[0], pitB[1], pitA[2], pitB[3]]
    wa = np.array([p.weight for p in pfA.particles]); wb = np.array([p.weight for p in pfB.particles]); ia = rng.choice(len(wa), 100, p=wa / wa.sum()); ib = rng.choice(len(wb), 100, p=wb / wb.sum())
    draws = np.array([[pfA.particles[a].kalman.mu[0], pfB.particles[b].kalman.mu[1], pfA.particles[a].kalman.mu[2], pfB.particles[b].kalman.mu[3], 0.0] for a, b in zip(ia, ib)])
    s = {"n": n, "err4": err4.tolist(), "nrmse4": float(np.sqrt(np.mean((err4 / SD4) ** 2))), "m2_4": m2, "pit4": pit, "sigma4": [float(np.sqrt(covA[0, 0])), float(np.sqrt(covB[0, 0])), float(np.sqrt(covA[1, 1])), float(np.sqrt(covB[1, 1]))]}
    s["plugin"] = task([th_hat], n); s["bayes"] = task(draws, n); return s

def run_dec(seed, mode):
    set_truth_level(seed); gt = QArrayEnv(C.GROUND_TRUTH); noise = C.GaussianReadoutNoise(0.05); R = noise.R_matrix(); sig = float(noise.sigma) if hasattr(noise, "sigma") else 0.05
    RA = R.copy(); RA[2, 2] = RA[3, 3] = 1e6; RB = R.copy(); RB[0, 0] = RB[1, 1] = 1e6
    rngA, rngB, rngO = np.random.default_rng(seed), np.random.default_rng(seed + 500_000), np.random.default_rng(seed + 900_000)
    (pfA, repA), (pfB, repB) = make_filter("A", rngA, seed), make_filter("B", rngB, seed); vgs, ys, snaps = [], [], []; t0 = time.time()
    n_repairs = [0]
    def select(pf, Rm, rng, wh):
        def call(): return select_next_measurement(pf, Rm, w_discrete=1.0, w_continuous=1.0, vg_range=C.VG_RANGE, n_candidates=C.N_CANDIDATES, T=C.T, seed_points=None, seed_fraction=0.5, seed_jitter_sigma=0.3, rng=rng, acquisition="argmax", batched=True)
        try: return call()
        except InfeasibleDeviceParamsError:                       # a particle sits on the edge of the simulator's buildable set (tiny pin-reset changes flip the root solve): replace it, retry once
            n_repairs[0] += repair(pf, seed, wh); return call()
    for step in range(120):
        envA = envB = None
        if mode == "parallel":
            sA, sB = select(pfA, RA, rngA, "A"), select(pfB, RB, rngB, "B"); vg = np.concatenate([np.asarray(sA.best_vg)[:2], np.asarray(sB.best_vg)[2:]]); envA, envB = sA.envs, sB.envs
        elif step % 2 == 0:
            sA = select(pfA, RA, rngA, "A"); vg = np.concatenate([np.asarray(sA.best_vg)[:2], [BG, BG]]); envA = sA.envs
        else:
            sB = select(pfB, RB, rngB, "B"); vg = np.concatenate([[BG, BG], np.asarray(sB.best_vg)[2:]]); envB = sB.envs
        y = C.observe(gt, vg, rngO, noise); vgs.append(vg.tolist()); ys.append(np.asarray(y).tolist())
        for pf, Rm, env, rng, wh in ((pfA, RA, envA, rngA, "A"), (pfB, RB, envB, rngB, "B")):
            try: pf.update(y, vg, Rm, T=C.T, envs=env, target_ess_frac=0.5)
            except InfeasibleDeviceParamsError:                   # same repair-and-retry as in select(), applied to the update (the filter that is not measured this step builds its own environments)
                n_repairs[0] += repair(pf, seed, wh); pf.update(y, vg, Rm, T=C.T, envs=None, target_ess_frac=0.5)
            pin(pf, wh)
            if C.should_resample(pf): pf.resample(rng, mu_jitter_scale=0.1); pin(pf, wh)
            if (step + 1) in CK7: rejuvenate_dec(pf, wh, np.array(vgs), np.array(ys), rng)
        if (step + 1) in SNAP: snaps.append(dec_snapshot(pfA, pfB, step + 1, rngO))
    return {"seed": seed, "level": level, "arm": "dec_" + mode, "init_particles_replaced": [repA, repB], "n_repaired_during_run": n_repairs[0], "truth": np.asarray(C.TRUE_VEC).tolist(), "snaps": snaps, "seconds": time.time() - t0, "readings": {"vgs": vgs, "ys": ys},
            "reachable": TS.DeviceGeometry(C.GROUND_TRUTH, C.VG_RANGE[1]).target_polytope()[2] is not None}

for seed in range(lo, hi + 1):
    fn = os.path.join(out, f"c2_{arm}_L{level:g}_seed{seed}.json")
    if os.path.exists(fn) or os.path.exists(fn + ".skip"): continue
    try:
        if arm == "joint":
            C.set_truth = set_truth_level; C.run_seed(seed, "samp_utB", ["active"], os.path.join(out, f"joint_L{level:g}")); print(f"[joint L{level:g} seed {seed}] done", flush=True); open(fn, "w").write("{}")
        else:
            res = run_dec(seed, "parallel" if arm == "dec" else "bg"); json.dump(res, open(fn, "w"))
            s = res["snaps"][-1]; print(f"[{arm} L{level:g} seed {seed}] n=120 nrmse4 {s['nrmse4']:.3f} m2_4 {s['m2_4']:.1f} plug {'ok' if s['plugin']['success'] else 'x'}/{s['plugin']['margin']:.2f} bayes {'ok' if s['bayes']['success'] else 'x'}/{s['bayes']['margin']:.2f} ({res['seconds']:.0f}s)", flush=True)
    except InfeasibleDeviceParamsError as e:
        open(fn + ".skip", "w").write(repr(e)); print(f"[{arm} L{level:g} seed {seed}] skipped: device infeasible at this C_cross", flush=True)
