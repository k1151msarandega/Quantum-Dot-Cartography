"""The ACT measurement loop on a simulated device (two capacitively coupled double dots).

Each step: choose the gate voltages with the highest expected information, take a
noisy charge reading, update the particle belief over the device parameters.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import qmc

from .candidate_search import select_next_measurement
from .local_candidates import local_candidate_states
from .model_options import ACT
from .noise_model import GaussianReadoutNoise
from .particle_init import CouplingStratum, SharedPriorSpec, init_particle_filter, sample_prior_truth
from .qarray_env import N_GATE, QArrayEnv
from .rejuvenation import rejuvenate
from .task_success import evaluate_task

KB = 8.617333262145e-5
TEMPERATURE = 100.0
SIGMA_READOUT = 0.05
E_CM = 0.3
PRIOR_SCALE = 2.0
VG_RANGE = (0.0, 1.5 / 0.06)
N_CANDIDATES = 20
CHECKPOINTS = (10, 20, 40, 60, 80, 100, 120)  # rejuvenation steps
PARAMETERS = ("E_c1", "E_c2", "alpha1", "alpha2", "cross_capacitance")


def _prior():
    shared = SharedPriorSpec(
        mean={"E_c1": 2.0, "E_c2": 2.0, "alpha1": 0.06, "alpha2": 0.06},
        std={"E_c1": 0.3 * PRIOR_SCALE, "E_c2": 0.3 * PRIOR_SCALE,
             "alpha1": 0.015 * PRIOR_SCALE, "alpha2": 0.015 * PRIOR_SCALE})
    strata = [CouplingStratum(0.0, 0.01 * PRIOR_SCALE, 0.34),
              CouplingStratum(0.05, 0.02 * PRIOR_SCALE, 0.33),
              CouplingStratum(0.12, 0.03 * PRIOR_SCALE, 0.33)]
    return shared, strata


def _prior_stats(n=3000):
    """Mean and SD of the prior restricted to physically feasible devices."""
    shared, strata = _prior()
    rng = np.random.default_rng(123)
    draws = np.array([sample_prior_truth(shared, strata, E_cm_intra1=E_CM, E_cm_intra2=E_CM, rng=rng)[0]
                      for _ in range(n)])
    return draws.std(0, ddof=1), draws.mean(0)


def _read_device(device, vg, rng, noise):
    """Sample a charge state from the thermal distribution, then add readout noise."""
    pred = device.soft_prediction(vg, T=TEMPERATURE)
    cand = local_candidate_states(pred[None, :], epsilon=0.02)
    if cand.shape[0] == 1:
        state = cand[0]
    else:
        z = -device.free_energy_at_candidates(cand, vg) / (KB * TEMPERATURE)
        p = np.exp(z - z.max())
        p /= p.sum()
        state = cand[rng.choice(len(cand), p=p)]
    return noise.sample(state, rng)


def run(seed=2000, steps=120, particles=40, strategy="act", progress=None):
    """Run one episode and return a JSON-serialisable result.

    seed      selects the simulated device (drawn from the prior) and the random stream
    strategy  "act" (active selection) or "sobol" (space-filling baseline)
    progress  optional callable(step, steps)
    """
    if strategy not in ("act", "sobol"):
        raise ValueError("strategy must be 'act' or 'sobol'")
    shared, strata = _prior()
    truth, truth_params = sample_prior_truth(
        shared, strata, E_cm_intra1=E_CM, E_cm_intra2=E_CM, rng=np.random.default_rng(10_000 + seed))
    prior_sd, prior_mean = _prior_stats()

    rng = np.random.default_rng(seed)
    pf = init_particle_filter(particles, shared, strata, 0.5 * prior_sd ** 2,
                              E_cm_intra1=E_CM, E_cm_intra2=E_CM, rng=rng, options=ACT,
                              kernel_shrink=0.5, prior_mean=prior_mean)
    device = QArrayEnv(truth_params)
    noise = GaussianReadoutNoise(SIGMA_READOUT)
    R = noise.R_matrix()

    if strategy == "sobol":
        m = int(np.ceil(np.log2(max(steps, 2))))
        pts = qmc.Sobol(d=N_GATE, scramble=True, seed=int(rng.integers(1 << 30))).random_base2(m)[:steps]
        grid = VG_RANGE[0] + pts * (VG_RANGE[1] - VG_RANGE[0])

    voltages, readings = [], []
    for step in range(steps):
        envs = None
        if strategy == "act":
            choice = select_next_measurement(
                pf, R, w_discrete=1.0, w_continuous=1.0, vg_range=VG_RANGE,
                n_candidates=N_CANDIDATES, T=TEMPERATURE, rng=rng, batched=True)
            vg, envs = choice.best_vg, choice.envs
        else:
            vg = grid[step]
        y = _read_device(device, vg, rng, noise)
        voltages.append(np.asarray(vg).tolist())
        readings.append(np.asarray(y).tolist())
        pf.update(y, vg, R, T=TEMPERATURE, envs=envs, target_ess_frac=0.5)
        if pf.last_beta < 1.0 or pf.effective_sample_size() < 0.5 * pf.n_particles:
            pf.resample(rng, mu_jitter_scale=0.1)
        if step + 1 in CHECKPOINTS:
            rejuvenate(pf, np.array(voltages), np.array(readings), rng, scale_prior=PRIOR_SCALE,
                       sweeps=24, T=TEMPERATURE, E_cm=E_CM, sigma=SIGMA_READOUT)
        if progress:
            progress(step + 1, steps)

    estimate = pf.weighted_mean_mu()
    task = evaluate_task(pf, truth_params, T=TEMPERATURE, vg_max=VG_RANGE[1],
                         rng=np.random.default_rng(777_000 + steps))
    return {
        "seed": seed, "strategy": strategy, "parameters": list(PARAMETERS),
        "truth": np.asarray(truth).tolist(), "estimate": estimate.tolist(),
        "estimate_sd": np.sqrt(np.diag(pf.mixture_covariance())).tolist(),
        "nrmse": float(np.sqrt(np.mean(((estimate - truth) / prior_sd) ** 2))),
        "target_voltages": task["v_star"], "target_reached": task["success"],
        "voltages": voltages, "readings": readings,
    }
