from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kalman import N_PARAMS, ParticleKalmanFilter
from .model_options import DEFAULT_OPTIONS, ModelOptions
from .particle_filter import OccupationParticle, RBParticleFilter
from .qarray_env import DeviceParams, InfeasibleDeviceParamsError, QArrayEnv, TRACKED_PARAM_FIELDS

_SHARED_FIELDS = tuple(f for f in TRACKED_PARAM_FIELDS if f != "cross_capacitance")


@dataclass(frozen=True)
class SharedPriorSpec:
    mean: dict
    std: dict


@dataclass(frozen=True)
class CouplingStratum:
    mean: float
    std: float
    weight: float


def _allocate_stratum_counts(n_particles, strata):
    weights = np.array([s.weight for s in strata], dtype=np.float64)
    raw = weights * n_particles
    floors = np.floor(raw).astype(int)
    remainder = n_particles - floors.sum()
    order = np.argsort(-(raw - floors))
    counts = floors.copy()
    for idx in order[:remainder]:
        counts[idx] += 1
    return counts.tolist()


def _sample_particle_mu(shared_prior, stratum, rng):
    vec = np.zeros(N_PARAMS)
    for i, f in enumerate(TRACKED_PARAM_FIELDS):
        if f == "cross_capacitance":
            vec[i] = rng.normal(stratum.mean, stratum.std)
        else:
            vec[i] = rng.normal(shared_prior.mean[f], shared_prior.std[f])
    return vec


def init_particle_filter(n_particles, shared_prior, coupling_strata, prior_sigma_diag, *,
                         E_cm_intra1, E_cm_intra2, rng=None, max_resample_attempts=50,
                         max_backoffs=5, options: ModelOptions = DEFAULT_OPTIONS, kernel_shrink=None, prior_mean=None):
    if rng is None:
        rng = np.random.default_rng()
    Sigma0 = np.diag(np.asarray(prior_sigma_diag, dtype=np.float64))
    counts = _allocate_stratum_counts(n_particles, coupling_strata)
    particles = []
    for stratum, count in zip(coupling_strata, counts):
        for _ in range(count):
            last_error = None
            for _attempt in range(max_resample_attempts):
                mu = _sample_particle_mu(shared_prior, stratum, rng)
                if kernel_shrink is not None:
                    # matched initial belief: shrink the sampled mean toward the prior mean by sqrt(1-lam) and give each
                    # particle Sigma0 = lam * prior variance (pass that as prior_sigma_diag), so that the MIXTURE variance
                    # (between + within) equals the nominal prior variance instead of exceeding it.
                    pm = np.asarray(prior_mean, dtype=np.float64)
                    mu = pm + np.sqrt(1.0 - kernel_shrink) * (mu - pm)
                params = DeviceParams(E_cm_intra1=E_cm_intra1, E_cm_intra2=E_cm_intra2,
                                      **dict(zip(TRACKED_PARAM_FIELDS, mu)))
                try:
                    QArrayEnv(params)
                except InfeasibleDeviceParamsError as e:
                    last_error = e
                    continue
                pkf = ParticleKalmanFilter(mu=mu, Sigma=Sigma0.copy(), E_cm_intra1=E_cm_intra1,
                                           E_cm_intra2=E_cm_intra2, max_backoffs=max_backoffs)
                particles.append(OccupationParticle(kalman=pkf, weight=1.0))
                break
            else:
                raise InfeasibleDeviceParamsError(f"no feasible particle: {last_error}")
    return RBParticleFilter(particles=particles, options=options)


def sample_prior_truth(shared_prior, coupling_strata, *, E_cm_intra1, E_cm_intra2, rng, max_attempts=200):
    """Draw one 'true' device from the SAME distribution the filter's particle means are drawn from
    (shared Gaussians for E_c/alpha, coupling stratum chosen by weight), under the SAME feasibility
    truncation (QArrayEnv must construct). Used for simulation-based calibration: with truths drawn
    from the prior, a calibrated posterior has E[m2] = 5 averaged over truths."""
    weights = np.array([s.weight for s in coupling_strata], dtype=np.float64)
    weights = weights / weights.sum()
    for _ in range(max_attempts):
        stratum = coupling_strata[int(rng.choice(len(coupling_strata), p=weights))]
        mu = _sample_particle_mu(shared_prior, stratum, rng)
        params = DeviceParams(E_cm_intra1=E_cm_intra1, E_cm_intra2=E_cm_intra2,
                              **dict(zip(TRACKED_PARAM_FIELDS, mu)))
        try:
            QArrayEnv(params)
        except InfeasibleDeviceParamsError:
            continue
        return mu, params
    raise InfeasibleDeviceParamsError("no feasible truth drawn")
