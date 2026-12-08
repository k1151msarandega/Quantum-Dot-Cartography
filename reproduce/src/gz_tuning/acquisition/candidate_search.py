# src/gz_tuning/acquisition/candidate_search.py
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qarray_env import N_GATE, QArrayEnv
from two_dial import compute_ig_total


def build_particle_envs(pf):
    envs = [QArrayEnv(p.kalman.params) for p in pf.particles]
    x0_bases = [np.diag(env._Cdd).copy() for env in envs]
    return envs, x0_bases


@dataclass(frozen=True)
class CandidateSearchResult:
    best_vg: np.ndarray
    best_ig: float
    all_vg: np.ndarray
    all_ig: np.ndarray
    envs: list
    x0_bases: list
    all_ig_bald: np.ndarray = None
    all_ig_fim: np.ndarray = None


def select_next_measurement(pf, R, *, w_discrete, w_continuous, vg_range=(0.0, 15.0), n_candidates=50,
                            T=0.05, seed_points=None, seed_fraction=0.5, seed_jitter_sigma=0.3,
                            rng=None, acquisition="argmax", batched=False):
    """argmax_v IG_total(v) over a candidate batch. acquisition="random" skips
    scoring and picks a random candidate from the SAME proposal batch (ablation:
    isolates the value of the argmax from the value of the proposal mechanism)."""
    if rng is None:
        rng = np.random.default_rng()
    envs, x0_bases = build_particle_envs(pf)

    lo, hi = vg_range
    if seed_points is not None and len(seed_points) > 0:
        n_seeded = int(round(n_candidates * seed_fraction))
        n_uniform = n_candidates - n_seeded
        idx = rng.integers(0, len(seed_points), size=n_seeded)
        seeded = np.clip(seed_points[idx] + rng.normal(0.0, seed_jitter_sigma, size=(n_seeded, N_GATE)), lo, hi)
        uniform = rng.uniform(lo, hi, size=(n_uniform, N_GATE))
        candidates = np.concatenate([seeded, uniform], axis=0)
    else:
        candidates = rng.uniform(lo, hi, size=(n_candidates, N_GATE))

    ig_values = np.empty(n_candidates)
    ig_bald = np.empty(n_candidates)
    ig_fim = np.empty(n_candidates)
    if acquisition == "random":
        ig_values[:] = 0.0; ig_bald[:] = np.nan; ig_fim[:] = np.nan
        best_idx = int(rng.integers(0, n_candidates))
    elif batched:
        # one Jacobian solve per particle + one vmapped call over all candidates (see batched_fim.py); same maths as the loop below
        from bald import compute_ig_bald
        from batched_fim import batched_observation_jacobians, ig_fim_from_H
        H = batched_observation_jacobians([p.kalman.params for p in pf.particles], candidates, T=T,
                                          log_x0s=[np.log(x) for x in x0_bases])
        ig_fim[:] = ig_fim_from_H(pf, H, R)
        for i, vg in enumerate(candidates):
            ig_bald[i] = compute_ig_bald(pf, vg, T=T, envs=envs)
        ig_values[:] = w_discrete * ig_bald + w_continuous * ig_fim
        best_idx = int(np.argmax(ig_values))
    else:
        for i, vg in enumerate(candidates):
            ig_values[i], ig_bald[i], ig_fim[i] = compute_ig_total(
                pf, vg, R, w_discrete=w_discrete, w_continuous=w_continuous, T=T,
                envs=envs, x0_bases=x0_bases, return_parts=True)
        best_idx = int(np.argmax(ig_values))
    return CandidateSearchResult(candidates[best_idx], float(ig_values[best_idx]), candidates,
                                 ig_values, envs, x0_bases, ig_bald, ig_fim)
