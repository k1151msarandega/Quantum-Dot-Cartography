from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from qarray_env import N_GATE


@dataclass
class CoarseSweepResult:
    seed_points: np.ndarray
    n_measurements: int
    n_transitions_found: int
    beta_trace: np.ndarray = field(default_factory=lambda: np.empty(0))
    log: list = field(default_factory=list)   # [(vg, y), ...] in measurement order


def run_coarse_sweep(pf, ground_truth, noise, *, vg_range=(0.0, 15.0), n_points_per_line=25,
                     background_fractions=(1 / 3, 2 / 3), T=0.05, ess_resample_frac=0.5,
                     mu_jitter_scale=0.1, target_ess_frac=0.5, rng=None, verbose=False, should_resample=None, callback=None, measure=None):
    if rng is None:
        rng = np.random.default_rng()
    lo, hi = vg_range
    background_values = [lo + f * (hi - lo) for f in background_fractions]
    sweep_axis = np.linspace(lo, hi, n_points_per_line)
    R = noise.R_matrix()
    n_particles = pf.n_particles

    seed_points, beta_trace, log = [], [], []
    n_measurements = 0
    for gate_idx in range(N_GATE):
        for bg_val in background_values:
            line_vgs = np.full((n_points_per_line, N_GATE), bg_val)
            line_vgs[:, gate_idx] = sweep_axis
            prev_rounded = prev_vg = None
            for vg in line_vgs:
                measured = measure(ground_truth, vg, rng) if measure is not None else noise.sample(ground_truth.soft_prediction(vg, T=T), rng)
                log.append((vg.tolist(), np.asarray(measured).tolist()))
                pf.update(measured, vg, R, T=T, target_ess_frac=target_ess_frac)
                n_measurements += 1
                beta_trace.append(pf.last_beta)
                if (should_resample(pf) if should_resample else pf.effective_sample_size() < ess_resample_frac * n_particles):
                    pf.resample(rng, mu_jitter_scale=mu_jitter_scale)
                    n_resamples = getattr(pf, '_n_resamples', 0) + 1; pf._n_resamples = n_resamples
                if callback is not None:
                    callback(pf, vg, measured, n_measurements)
                rounded = np.round(measured)
                if prev_rounded is not None and not np.array_equal(rounded, prev_rounded):
                    seed_points.append(0.5 * (vg + prev_vg))
                prev_rounded, prev_vg = rounded, vg

    seed_array = np.array(seed_points) if seed_points else np.empty((0, N_GATE))
    return CoarseSweepResult(seed_array, n_measurements, len(seed_points), np.array(beta_trace), log)
