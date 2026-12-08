from __future__ import annotations

import numpy as np

from .local_candidates import entropy as _entropy, local_candidate_states as _local_candidate_states
from .model_options import boltzmann_scale
from .qarray_env import QArrayEnv


def candidate_distribution(env, candidates, vg, kT):
    F = env.free_energy_at_candidates(candidates, vg)
    z = -F / kT
    z -= z.max()
    w = np.exp(z)
    return w / w.sum()


def compute_ig_bald(pf, vg, *, T: float = 0.05, epsilon: float = 0.02, envs=None) -> float:
    """Exact joint-entropy BALD. The Boltzmann scale follows pf.options
    (legacy: T; corrected: k_B*T, matching QArray's own softening)."""
    vg = np.asarray(vg, dtype=np.float64)
    weights = np.array([p.weight for p in pf.particles])
    if envs is None:
        envs = [QArrayEnv(p.kalman.params) for p in pf.particles]
    elif len(envs) != len(pf.particles):
        raise ValueError(f"envs has {len(envs)} entries but pf has {len(pf.particles)} particles")
    kT = boltzmann_scale(T, pf.options)
    predictions = np.stack([env.soft_prediction(vg, T=T) for env in envs])

    candidates = _local_candidate_states(predictions, epsilon=epsilon)
    K = candidates.shape[0]
    if K == 1:
        return 0.0

    P = np.zeros((len(pf.particles), K))
    for i, env in enumerate(envs):
        P[i] = candidate_distribution(env, candidates, vg, kT)

    mixture = weights @ P
    return float(_entropy(mixture) - weights @ _entropy(P, axis=1))
