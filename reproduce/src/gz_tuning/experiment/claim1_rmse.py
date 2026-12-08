# src/gz_tuning/experiment/claim1_rmse.py
"""
Claim 1 re-instrumented: active vs raster, graded against GROUND TRUTH, not only the filter's own covariance.

Per step we record
  - within_cov / between_cov     the filter's REPORTED uncertainty (what the white paper graded on)
  - err_*                         weighted-mean parameter error vs truth (5-vector), nRMSE in prior-std units
  - m2                            Mahalanobis^2 of the truth under the filter's FULL reported covariance
                                  (within + between). A calibrated 5-parameter belief has E[m2] ~= 5; m2 >> 5
                                  with a shrinking covariance is exactly the "confidently wrong" failure mode.
  - champ_nrmse                   error of the highest-weight particle (the Phase-2 MAP proxy)
  - ess
Arms (all share the identical Phase-0 coarse sweep per seed/option, via deepcopy):
  active                 two-dial argmax (as in the white paper)
  active_random          random candidate from the SAME proposal batch (is the argmax doing the work?)
  raster_prefix_noresamp original stage-2 protocol: first-N prefix of the alternating grid, NO resampling
  raster_prefix          same grid prefix, ESS-triggered resampling like the active arm
  raster_strided         alternating grids evenly strided over the full range (covers both DQDs)
  sobol4d                scrambled-Sobol blind space-filling over 4D
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from candidate_search import select_next_measurement
from coarse_sweep import run_coarse_sweep
from kalman import DEFAULT_SCALE
from model_options import CORRECTED, LEGACY, ModelOptions
from noise_model import GaussianReadoutNoise
from particle_init import CouplingStratum, SharedPriorSpec, init_particle_filter, sample_prior_truth
from scipy.stats import norm
from local_candidates import local_candidate_states
from qarray_env import DeviceParams, QArrayEnv
from raster_scan import build_raster_grid

GROUND_TRUTH = DeviceParams(E_c1=2.1, E_c2=2.1, alpha1=0.06, alpha2=0.06,
                            E_cm_intra1=0.3, E_cm_intra2=0.3, cross_capacitance=0.05)
TRUE_VEC = np.array([2.1, 2.1, 0.06, 0.06, 0.05])
VG_RANGE = (0.0, 1.0 / 0.06)
PRIOR_SCALE = 1.0      # benchmark v2 difficulty axis: multiplies every prior SD (means fixed)
RECORD_NIS = False      # diagnostics: store the per-update NIS decomposition (sweep and arms)
FILTER_ECM_MULT = 1.0    # model mismatch: the FILTER assumes E_cm,intra = 0.3 * mult (the simulated device keeps 0.3)
FILTER_SIGMA_MULT = 1.0  # model mismatch: the FILTER assumes readout sigma = 0.05 * mult (the simulated sensor keeps 0.05)
FILTER_T_MULT = 1.0      # model mismatch: the FILTER assumes temperature T * mult (the simulated readout keeps T)
FILTER_SEED_OFFSET = 0   # control experiments: shifts ONLY the filter/arm random stream; the truth (seed-determined) is unchanged
BATCHED = False       # use batched_fim (one solve per particle + vmap over candidates) in acquisition
SWEEP_POINTS = 10      # Phase-0 points per line (0 = no Phase 0: active from the prior)
N_PARTICLES, N_STEPS, N_CANDIDATES, T = 10, 40, 20, 100.0
PRIOR_SD = None   # set from prior_stats() in _init_prior_sd(); the old constant used 0.03 for C_cross (empirical: 0.049)

OPTION_SETS = {
    "legacy": LEGACY,                                   # R-weights, exp(-F/T)      (white-paper pipeline)
    "thermal": ModelOptions("R", "kB", "jax"),          # R-weights, exp(-F/(kB T)) (thermal fix only)
    "S": ModelOptions("S", "legacy", "jax"),            # S-weights, exp(-F/T)      (weighting fix only)
    "corrected": CORRECTED,                             # both fixes
    "damped": ModelOptions("R", "legacy", "jax", "damped"),
    # kB-convention presets (the convention the model description states); "kB" is the harness default
    "kB": ModelOptions("R", "kB", "jax"),
    "kB_notemper": ModelOptions("R", "kB", "jax", "ekf", "off"),
    "kB_gated": ModelOptions("R", "kB", "jax", "gated"),
    "kB_S": ModelOptions("S", "kB", "jax"),
    # matched pairs (generator channel set by --channel): soft <-> soft likelihood ; sampled <-> mixture + Bernoulli noise
    "soft": ModelOptions("R", "kB", "jax", "ekf", "single", likelihood="soft"),
    "soft_gated": ModelOptions("R", "kB", "jax", "gated", "single", likelihood="soft"),
    "soft_bern": ModelOptions("R", "kB", "jax", "ekf", "single", likelihood="soft", kalman_noise="bernoulli"),   # cross-test: Bernoulli-inflated Kalman noise on the soft channel
    "samp_full": ModelOptions("R", "kB", "jax", "ekf", "single", likelihood="mixture", kalman_noise="bernoulli_full"),
    "soft_full": ModelOptions("R", "kB", "jax", "ekf", "single", likelihood="soft", kalman_noise="bernoulli_full"),
    "samp_utA": ModelOptions("R", "kB", "jax", "ekf", "single", likelihood="mixture", kalman_noise="ut_diag"),    # belief-averaged Bernoulli variance
    "samp_utB": ModelOptions("R", "kB", "jax", "ekf", "single", likelihood="mixture", kalman_noise="ut_slr"),     # + statistical linearisation
    "samp": ModelOptions("R", "kB", "jax", "ekf", "single", likelihood="mixture", kalman_noise="bernoulli"),
    "samp_gated": ModelOptions("R", "kB", "jax", "gated", "single", likelihood="mixture", kalman_noise="bernoulli"),
    # resampling-kernel test (regularised particle filter)
    "kB_gated_kern": ModelOptions("R", "kB", "jax", "gated", "single", resample_kernel="ensemble"),
    "soft_gated_kern": ModelOptions("R", "kB", "jax", "gated", "single", likelihood="soft", resample_kernel="ensemble"),
    "kB_S_notemper": ModelOptions("S", "kB", "jax", "ekf", "off"),
}
RESAMPLE_RULE = "legacy"   # legacy: ESS < 0.5N | "tempered": resample whenever tempering engaged (beta<1) or ESS<0.5N


def should_resample(pf):
    n = pf.n_particles
    if RESAMPLE_RULE == "tempered":
        return pf.last_beta < 1.0 or pf.effective_sample_size() < 0.5 * n
    return pf.effective_sample_size() < 0.5 * n


ARMS = ["active", "active_random", "raster_prefix_noresamp", "raster_prefix", "raster_strided", "sobol4d"]


def prior_spec():
    sp = SharedPriorSpec(mean={"E_c1": 2.0, "E_c2": 2.0, "alpha1": 0.06, "alpha2": 0.06},
                         std={"E_c1": 0.3 * PRIOR_SCALE, "E_c2": 0.3 * PRIOR_SCALE, "alpha1": 0.015 * PRIOR_SCALE, "alpha2": 0.015 * PRIOR_SCALE})
    strata = [CouplingStratum(0.0, 0.01 * PRIOR_SCALE, 0.34), CouplingStratum(0.05, 0.02 * PRIOR_SCALE, 0.33), CouplingStratum(0.12, 0.03 * PRIOR_SCALE, 0.33)]
    psd = np.array([0.09, 0.09, 0.000225, 0.000225, 0.0009]) * PRIOR_SCALE ** 2
    return sp, strata, psd


def build_pf(rng, options):
    sp, strata, psd = prior_spec()
    if INIT == "matched":
        sd, mean = prior_stats()
        return init_particle_filter(N_PARTICLES, sp, strata, INIT_LAMBDA * sd ** 2, E_cm_intra1=0.3 * FILTER_ECM_MULT, E_cm_intra2=0.3 * FILTER_ECM_MULT,
                                    rng=rng, options=options, kernel_shrink=INIT_LAMBDA, prior_mean=mean)
    return init_particle_filter(N_PARTICLES, sp, strata, psd, E_cm_intra1=0.3 * FILTER_ECM_MULT, E_cm_intra2=0.3 * FILTER_ECM_MULT,
                                rng=rng, options=options)


def observe(gt, vg, rng, noise):
    """The simulator's readout channel (see CHANNEL)."""
    pred = gt.soft_prediction(vg, T=T)
    if CHANNEL == "soft":
        return noise.sample(pred, rng)
    cand = local_candidate_states(pred[None, :], epsilon=0.02)
    if cand.shape[0] == 1:
        k = cand[0]
    else:
        z = -gt.free_energy_at_candidates(cand, vg) / (8.617333262145e-5 * T)
        pk = np.exp(z - z.max()); pk /= pk.sum()
        k = cand[rng.choice(len(cand), p=pk)]
    return noise.sample(k, rng)


_STATS_BASE = os.path.join(os.environ.get("QDOT_RESULTS", "results"), "prior_stats")


def _stats_cache():
    return _STATS_BASE + (".npz" if PRIOR_SCALE == 1.0 else f"_x{PRIOR_SCALE:g}.npz")


def prior_stats(n=3000):
    """Empirical mean/SD of the feasibility-truncated generative prior (the distribution truths are drawn from)."""
    if os.path.exists(_stats_cache()):
        z = np.load(_stats_cache()); return z["sd"], z["mean"]
    sp, strata, _ = prior_spec(); rng = np.random.default_rng(123)
    T_ = np.array([sample_prior_truth(sp, strata, E_cm_intra1=0.3, E_cm_intra2=0.3, rng=rng)[0] for _ in range(n)])
    os.makedirs(os.path.dirname(_stats_cache()), exist_ok=True)
    np.savez(_stats_cache(), sd=T_.std(0, ddof=1), mean=T_.mean(0)); return T_.std(0, ddof=1), T_.mean(0)


INIT = "legacy"      # "legacy": particle means ~ prior AND Sigma0 = prior var (mixture variance ~ 2x prior)
                     # "matched": means shrunk by sqrt(1-lam), Sigma0 = lam*prior var -> mixture variance = prior variance
INIT_LAMBDA = 0.5
CHANNEL = "soft"     # generator: "soft" y = soft_pred + N(0,R) | "sampled" y = k + N(0,R), k ~ Boltzmann over local candidates
TRUTH_MODE = "fixed"   # "fixed": the single nominal device | "prior": draw theta* from the filter's own prior


def set_truth(seed):
    """Set the module-level ground truth for this seed (generator and filter prior truncated identically)."""
    global GROUND_TRUTH, TRUE_VEC
    if TRUTH_MODE == "prior":
        sp, strata, _ = prior_spec()
        mu, params = sample_prior_truth(sp, strata, E_cm_intra1=0.3, E_cm_intra2=0.3,
                                        rng=np.random.default_rng(10_000 + seed))
        GROUND_TRUTH, TRUE_VEC = params, np.asarray(mu, dtype=np.float64)


def pit_values(pf, truth):
    """Probability-integral transform of the truth under each parameter's mixture marginal
    (uniform on [0,1] if the belief is calibrated)."""
    w = np.array([p.weight for p in pf.particles])
    mus = np.stack([p.kalman.mu for p in pf.particles])
    sds = np.sqrt(np.maximum(np.stack([np.diag(p.kalman.Sigma) for p in pf.particles]), 1e-300))
    return (w[:, None] * norm.cdf((truth[None, :] - mus) / sds)).sum(0).tolist()


def _prior_sd():
    global PRIOR_SD
    if PRIOR_SD is None:
        PRIOR_SD = prior_stats()[0]
    return PRIOR_SD


def snapshot(pf, n_meas):
    mu = pf.weighted_mean_mu()
    err = mu - TRUE_VEC
    z = err / _prior_sd()
    cov = pf.mixture_covariance()
    if not (np.all(np.isfinite(cov)) and np.all(np.isfinite(mu))):
        return {"n": n_meas, "nonfinite": True, "within_cov": float("nan"), "between_cov": float("nan"),
                "err": [float("nan")] * 5, "sigma": [float("nan")] * 5, "pit": [float("nan")] * 5, "n_updates": pf.n_updates, "n_gated": pf.n_gated, "n_rejected": pf.n_rejected, "n_nonfinite_H": pf.n_nonfinite_H, "nrmse": float("nan"), "nrmse_no_coupling": float("nan"),
                "m2": float("nan"), "champ_nrmse": float("nan"), "ess": float("nan"),
                "n_resamples": getattr(pf, "_n_resamples", 0), "beta": pf.last_beta}
    ev, U = np.linalg.eigh(cov)
    ev = np.maximum(ev, 1e-14)
    m2 = float(np.sum((U.T @ err) ** 2 / ev))
    w = np.array([p.weight for p in pf.particles])
    champ = pf.particles[int(np.argmax(w))].kalman.mu
    # --- tail / coverage diagnostics (do not touch any random stream) ---
    mus_ = np.stack([p.kalman.mu for p in pf.particles]); sg_ = np.stack([p.kalman.Sigma for p in pf.particles])
    e_ = TRUE_VEC[None, :] - mus_
    try:
        maha_ = np.array([float(e_[i] @ np.linalg.solve(sg_[i], e_[i])) for i in range(len(mus_))])
    except np.linalg.LinAlgError:
        maha_ = np.full(len(mus_), np.nan)
    pdist_ = np.linalg.norm(e_ / _prior_sd()[None, :], axis=1)
    j_ = int(np.nanargmin(pdist_)) if np.all(np.isfinite(pdist_)) else 0
    sdv_ = np.sqrt(np.maximum(np.stack([np.diag(s) for s in sg_]), 1e-300))
    from scipy.stats import norm as _norm
    mass0_ = (w[:, None] * _norm.cdf((0.0 - mus_) / sdv_)).sum(0)                  # belief mass below zero, per parameter
    pit_ = np.array(pit_values(pf, TRUE_VEC)); pit_t_ = np.clip((pit_ - mass0_) / np.maximum(1.0 - mass0_, 1e-12), 0.0, 1.0)
    diag_ = {"min_maha_particle": float(np.nanmin(maha_)), "min_prior_dist": float(pdist_.min()), "w_nearest": float(w[j_] / w.sum()),
             "mass_below0": mass0_.tolist(), "pit_trunc": pit_t_.tolist()}
    return {
        **diag_,
        "n": n_meas,
        "within_cov": pf.within_particle_covariance(),
        "between_cov": pf.between_particle_covariance(),
        "err": err.tolist(),
        "sigma": np.sqrt(np.diag(cov)).tolist(),
        "pit": pit_values(pf, TRUE_VEC),
        "n_updates": pf.n_updates, "n_gated": pf.n_gated, "n_rejected": pf.n_rejected,   # reported per-parameter SD of the full mixture belief
        "nrmse": float(np.sqrt(np.mean(z ** 2))),
        "nrmse_no_coupling": float(np.sqrt(np.mean(z[:4] ** 2))),
        "m2": m2,
        "champ_nrmse": float(np.sqrt(np.mean(((champ - TRUE_VEC) / _prior_sd()) ** 2))),
        "ess": pf.effective_sample_size(),
        "n_resamples": getattr(pf, "_n_resamples", 0),
        "beta": pf.last_beta,
        "n_nonfinite_H": pf.n_nonfinite_H, "n_ut_fallback": getattr(pf, "n_ut_fallback", 0),
    }


TASK_STEPS = (0, 1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 60, 80, 96, 120)   # active-step counts; the final step is always snapshotted too


def task_snapshot(pf, tag):
    """Plug-in task metric; uses its OWN rng so the arms' random streams (and hence results) are unchanged."""
    import task_success as ts
    rng = np.random.default_rng(777_000 + int(tag))
    try:
        return ts.evaluate_task(pf, GROUND_TRUTH, T=T * FILTER_T_MULT, vg_max=VG_RANGE[1], rng=rng)
    except Exception as exc:                      # never let the diagnostic kill a run
        return {"error": repr(exc)}


REJUV = []   # checkpoints (number of readings) at which resample-move rejuvenation runs; empty = off
REJUV_SWEEPS = 24
KALMAN_OFF = False   # ablation: per-particle covariance pinned to a tiny floor (EKF/unscented layer inert; particles are points)

def pin_sigma(pf):
    _, sdp, _ = __import__('ref_sampler').prior_spec(PRIOR_SCALE); fl = np.diag((1e-4 * np.array([*sdp, 0.04 * PRIOR_SCALE])) ** 2)
    for p in pf.particles: p.kalman.Sigma = fl.copy()

def run_arm(arm, pf, rng, coarse, gt, noise, R):
    if KALMAN_OFF: pin_sigma(pf)
    trace = [snapshot(pf, coarse.n_measurements)]
    trace[0]["task"] = task_snapshot(pf, 0)
    log = []
    resample_on = arm != "raster_prefix_noresamp"
    seed_points = coarse.seed_points if coarse.n_transitions_found > 0 else None

    if arm in ("raster_prefix_noresamp", "raster_prefix"):
        grid = build_raster_grid(VG_RANGE, 20, mode="alternating", n_alternations=6)
    elif arm == "raster_strided":
        grid = build_raster_grid(VG_RANGE, 20, mode="alternating_strided", budget=N_STEPS)
    elif arm == "sobol4d":
        grid = build_raster_grid(VG_RANGE, 20, mode="sobol4d", budget=N_STEPS, seed=int(rng.integers(1 << 30)))

    for step in range(N_STEPS):
        envs = None
        if arm in ("active", "active_random"):
            s = select_next_measurement(
                pf, R, w_discrete=1.0, w_continuous=1.0, vg_range=VG_RANGE, n_candidates=N_CANDIDATES, T=T * FILTER_T_MULT,
                seed_points=seed_points, seed_fraction=0.5, seed_jitter_sigma=0.3, rng=rng,
                acquisition="random" if arm == "active_random" else "argmax", batched=BATCHED)
            vg, envs = s.best_vg, s.envs
        else:
            vg = grid[step % len(grid)]
        measured = observe(gt, vg, rng, noise)
        log.append((np.asarray(vg).tolist(), np.asarray(measured).tolist()))
        pf.update(measured, vg, R, T=T * FILTER_T_MULT, envs=envs, target_ess_frac=0.5)
        if KALMAN_OFF: pin_sigma(pf)
        if resample_on and should_resample(pf):
            pf.resample(rng, mu_jitter_scale=0.1)
            pf._n_resamples = getattr(pf, "_n_resamples", 0) + 1
        if (step + 1) in REJUV:
            import rejuvenation as _rj
            assert SWEEP_POINTS == 0, "rejuvenation needs all readings in the log (no Phase 0)"
            _rj.rejuvenate(pf, np.array([l[0] for l in log]), np.array([l[1] for l in log]), rng, scale_prior=PRIOR_SCALE, sweeps=REJUV_SWEEPS, kalman_off=KALMAN_OFF, T=T * FILTER_T_MULT, E_cm=0.3 * FILTER_ECM_MULT, sigma=0.05 * FILTER_SIGMA_MULT)
        trace.append(snapshot(pf, coarse.n_measurements + step + 1))
        if (step + 1) in TASK_STEPS or (step + 1) == N_STEPS:
            trace[-1]["task"] = task_snapshot(pf, step + 1)
    return trace, log


def run_metadata(options):
    here = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha1()
    for fn in sorted(f for f in os.listdir(here) if f.endswith(".py")):
        h.update(open(os.path.join(here, fn), "rb").read())
    return {"options": dataclasses.asdict(options), "resample_rule": RESAMPLE_RULE,
            "N_PARTICLES": N_PARTICLES, "N_STEPS": N_STEPS, "N_CANDIDATES": N_CANDIDATES, "T": T,
            "VG_RANGE": list(VG_RANGE), "prior_scale": PRIOR_SCALE, "sweep_points": SWEEP_POINTS, "TRUE_VEC": TRUE_VEC.tolist(), "init": INIT, "init_lambda": INIT_LAMBDA, "channel": CHANNEL, "filter_ecm_mult": FILTER_ECM_MULT, "filter_T_mult": FILTER_T_MULT, "filter_sigma_mult": FILTER_SIGMA_MULT, "rejuv": REJUV, "kalman_off": KALMAN_OFF, "rejuv_sweeps": REJUV_SWEEPS, "code_sha1": h.hexdigest()[:12]}


def run_seed(seed, option_name, arms, out_dir):
    options = OPTION_SETS[option_name]
    set_truth(seed)
    rng = np.random.default_rng(seed + FILTER_SEED_OFFSET)
    pf = build_pf(rng, options)
    pf.record_nis = RECORD_NIS
    prior_snap = snapshot(pf, 0)
    prior_snap["task"] = task_snapshot(pf, 999)
    import task_success as _ts
    task_ref = _ts.reference_points(GROUND_TRUTH, vg_max=VG_RANGE[1], rng=np.random.default_rng(555_000 + seed))
    # prior-mean baseline: the plug-in decision made from a one-particle belief at the prior mean (no data at all)
    from types import SimpleNamespace as _NS
    from kalman import vector_to_params as _v2p
    _pm_params = _v2p(prior_stats()[1], E_cm_intra1=0.3, E_cm_intra2=0.3)
    _pm_pf = _NS(particles=[_NS(weight=1.0, kalman=_NS(params=_pm_params))])
    _pm = _ts.evaluate_task(_pm_pf, GROUND_TRUTH, T=T, vg_max=VG_RANGE[1], rng=np.random.default_rng(555_500 + seed))
    task_ref["prior_mean_success"], task_ref["prior_mean_margin"], task_ref["reachable"] = _pm["success"], _pm["margin"], _pm["reachable"]
    gt = QArrayEnv(GROUND_TRUTH)
    noise = GaussianReadoutNoise(0.05)
    R = GaussianReadoutNoise(0.05 * FILTER_SIGMA_MULT).R_matrix()      # the filter's assumed noise; observations still come from `noise` (sigma 0.05)
    if SWEEP_POINTS > 0:
        coarse = run_coarse_sweep(pf, gt, noise, vg_range=VG_RANGE, n_points_per_line=SWEEP_POINTS,
                                  background_fractions=(1 / 3, 2 / 3), T=T, rng=rng, should_resample=should_resample,
                                  measure=lambda g, v, r: observe(g, v, r, noise))
    else:                                   # no Phase 0: the arms start from the prior belief
        from types import SimpleNamespace
        coarse = SimpleNamespace(n_measurements=0, n_transitions_found=0, seed_points=None, log=[])
    res = {"seed": seed, "option": option_name, "truth": TRUE_VEC.tolist(), "truth_mode": TRUTH_MODE, "n_coarse": coarse.n_measurements,
           "n_transitions": coarse.n_transitions_found, "arms": {}, "task_ref": task_ref,
           "meta": run_metadata(options), "prior": prior_snap,
           "post_sweep": snapshot(pf, coarse.n_measurements),     # "Phase-0 only" reference: no active/raster steps
           "coarse_log": coarse.log, "arm_logs": {}}
    for arm in arms:
        t0 = time.time()
        pf_a, rng_a = copy.deepcopy(pf), copy.deepcopy(rng)
        n_sweep_nis = len(pf_a.nis_log)
        res["arms"][arm], res["arm_logs"][arm] = run_arm(arm, pf_a, rng_a, coarse, gt, noise, R)
        if RECORD_NIS:
            res.setdefault("nis_arm", {})[arm] = pf_a.nis_log[n_sweep_nis:]
            res["nis_sweep"] = pf_a.nis_log[:n_sweep_nis]
        last = res["arms"][arm][-1]
        print(f"[{option_name} seed {seed}] {arm:24s} within={last['within_cov']:8.2f} nrmse={last['nrmse']:.3f} "
              f"m2={last['m2']:10.1f} ({time.time()-t0:.0f}s)", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"claim1_{option_name}_seed{seed}.json"), "w") as f:
        json.dump(res, f)
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--options", default="kB")
    ap.add_argument("--seeds", default="0,1,2,3,4,5")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", default=os.path.join(os.environ.get("QDOT_RESULTS", "results"), "claim1"))
    ap.add_argument("--resample", default="legacy")
    ap.add_argument("--truth", default="fixed", choices=["fixed", "prior"])
    ap.add_argument("--init", default="legacy", choices=["legacy", "matched"])
    ap.add_argument("--channel", default="soft", choices=["soft", "sampled"])
    ap.add_argument("--n_particles", type=int, default=N_PARTICLES)
    ap.add_argument("--prior_scale", type=float, default=1.0, help="benchmark v2: multiply every prior SD")
    ap.add_argument("--vg_max_mult", type=float, default=1.0, help="gate box = [0, mult/0.06]; v2 uses 1.5")
    ap.add_argument("--sweep_points", type=int, default=10, help="Phase-0 points per line; 0 = no Phase 0")
    ap.add_argument("--n_steps", type=int, default=N_STEPS)
    ap.add_argument("--record_nis", action="store_true", help="store the per-update NIS eigen-decomposition (diagnostic)")
    ap.add_argument("--filter_seed_offset", type=int, default=0, help="control: reroll the filter/arm random stream, same truth")
    ap.add_argument("--filter_ecm_mult", type=float, default=1.0, help="mismatch: filter assumes E_cm,intra = 0.3*mult")
    ap.add_argument("--filter_T_mult", type=float, default=1.0, help="mismatch: filter assumes temperature T*mult")
    ap.add_argument("--filter_sigma_mult", type=float, default=1.0, help="mismatch: filter assumes readout sigma = 0.05*mult")
    ap.add_argument("--rejuv", default="", help="comma list of reading counts at which to run resample-move rejuvenation (e.g. 10,20,40,60,80,100,120)")
    ap.add_argument("--kalman_off", action="store_true", help="ablation: no Kalman/unscented layer (point particles); combine with --rejuv for pure SMC with moves")
    ap.add_argument("--batched", action="store_true", help="batched acquisition Jacobians (identical maths, ~100x faster)")
    a = ap.parse_args()
    RESAMPLE_RULE = a.resample
    TRUTH_MODE = a.truth
    INIT, CHANNEL, N_PARTICLES = a.init, a.channel, a.n_particles
    PRIOR_SCALE, SWEEP_POINTS, N_STEPS, BATCHED, RECORD_NIS = a.prior_scale, a.sweep_points, a.n_steps, a.batched, a.record_nis
    FILTER_SEED_OFFSET = a.filter_seed_offset; FILTER_ECM_MULT, FILTER_T_MULT, FILTER_SIGMA_MULT = a.filter_ecm_mult, a.filter_T_mult, a.filter_sigma_mult
    VG_RANGE = (0.0, a.vg_max_mult / 0.06)
    REJUV = [int(x) for x in a.rejuv.split(",") if x]; KALMAN_OFF = a.kalman_off
    for opt in a.options.split(","):
        for s in [int(x) for x in a.seeds.split(",")]:
            run_seed(s, opt, a.arms.split(","), a.out)
