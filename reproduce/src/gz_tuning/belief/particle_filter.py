# src/gz_tuning/belief/particle_filter.py
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from kalman import DEFAULT_SCALE, N_PARAMS, ParticleKalmanFilter, normalized_logdet
from kalman import vector_to_params as _vec_to_params_for_feasibility
from local_candidates import local_candidate_states
from model_options import DEFAULT_OPTIONS, ModelOptions, boltzmann_scale
from qarray_env import N_DOT, N_GATE, QArrayEnv


def _ess_from_log_weights(log_weights: np.ndarray) -> float:
    lw = log_weights - log_weights.max()
    w = np.exp(lw)
    w /= w.sum()
    return float(1.0 / np.sum(w ** 2))


def _find_tempering_beta(log_prior_weights, log_lik, target_ess, *, tol=1e-3, max_iter=40) -> float:
    ess_at_1 = _ess_from_log_weights(log_prior_weights + log_lik)
    if ess_at_1 >= target_ess:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        ess_mid = _ess_from_log_weights(log_prior_weights + mid * log_lik)
        if ess_mid >= target_ess:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return lo


@dataclass
class OccupationParticle:
    kalman: ParticleKalmanFilter
    weight: float = 1.0


def _gaussian_log_likelihood(residual: np.ndarray, cov: np.ndarray) -> float:
    n = residual.shape[0]
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        raise ValueError(f"Covariance not positive definite (slogdet sign={sign})")
    quad = residual @ np.linalg.solve(cov, residual)
    return float(-0.5 * (n * np.log(2 * np.pi) + logdet + quad))


@dataclass
class RBParticleFilter:
    particles: list[OccupationParticle]
    options: ModelOptions = field(default=DEFAULT_OPTIONS)
    last_beta: float = field(default=1.0, init=False, repr=False)
    n_nonfinite_H: int = field(default=0, init=False, repr=False)
    record_nis: bool = field(default=False, init=False, repr=False)   # diagnostics: decompose the NIS of every Kalman update
    nis_log: list = field(default_factory=list, init=False, repr=False)
    n_ut_fallback: int = field(default=0, init=False, repr=False)  # particles that fell back to plain EKF noise in ut_* variants
    n_updates: int = field(default=0, init=False, repr=False)    # per-particle Kalman updates attempted
    n_gated: int = field(default=0, init=False, repr=False)      # skipped by the NIS gate
    n_rejected: int = field(default=0, init=False, repr=False)   # rejected after exhausting feasibility/line-search backoffs

    def __post_init__(self) -> None:
        self._normalize_weights()

    def _normalize_weights(self) -> None:
        weights = np.array([p.weight for p in self.particles])
        total = weights.sum()
        if total <= 0:
            raise ValueError(f"Particle weights sum to {total} <= 0.")
        for p in self.particles:
            p.weight = p.weight / total

    @property
    def n_particles(self) -> int:
        return len(self.particles)

    def predict(self, Q=None) -> None:
        for p in self.particles:
            p.kalman.predict(Q)

    def update(self, measured_occupation, vg, R, *, T=0.05, envs=None, candidate_epsilon=0.02,
               target_ess_frac=None) -> None:
        """Weight + Kalman update. Behaviour is controlled by self.options:
          likelihood_cov = "R": legacy, Gaussian with sensor covariance R only.
                         = "S": innovation covariance S_i = H_i Sigma_i H_i^T + R, so a
                                particle's own parameter uncertainty enters its weight.
          thermal_convention: scale used in the local-candidate Boltzmann weights.
        H is computed once per particle and reused by the Kalman update.
        """
        measured_occupation = np.asarray(measured_occupation, dtype=np.float64)
        vg = np.asarray(vg, dtype=np.float64)
        opts = self.options
        kT = boltzmann_scale(T, opts)

        log_prior_weights = np.log(np.array([p.weight for p in self.particles]))
        log_lik = np.zeros(self.n_particles)
        built_envs = []
        preds = []
        Hs = []
        Rs = []
        for i, p in enumerate(self.particles):
            env = envs[i] if envs is not None else QArrayEnv(p.kalman.params)
            built_envs.append(env)
            H = p.kalman.jacobian(vg, T=T, env=env)
            Hs.append(H)
            predicted = env.soft_prediction(vg, T=T)
            preds.append(predicted)
            # local candidate occupations and their Boltzmann probabilities under THIS particle
            candidates = local_candidate_states(predicted[None, :], epsilon=candidate_epsilon)
            if candidates.shape[0] > 1:
                F = env.free_energy_at_candidates(candidates, vg)
                neg_F_over_T = -F / kT
                neg_F_over_T -= neg_F_over_T.max()
                local_w = np.exp(neg_F_over_T)
                local_w /= local_w.sum()
            else:
                local_w = np.ones(1)
            if opts.kalman_noise == "bernoulli":
                frac = predicted - np.floor(predicted)
                R_i = R + np.diag(frac * (1.0 - frac))      # independent per-dot Bernoulli variance on top of sensor noise
            elif opts.kalman_noise in ("ut_diag", "ut_slr"):
                R_i = R                                      # placeholder; replaced by the belief-averaged moments below
            elif opts.kalman_noise == "bernoulli_full":
                # full covariance of the sampled occupation k: sum_k P_k (k - f)(k - f)^T. Captures the perfect
                # anticorrelation at an interdot transition (one binary outcome, not two independent ones).
                f_mean = local_w @ candidates
                D = candidates - f_mean
                R_i = R + (D * local_w[:, None]).T @ D
            else:
                R_i = R
            Rs.append(R_i)
            # covariance used to WEIGHT: the soft likelihood models y = soft_pred + noise (so uses R_i);
            # the integer-centred mixture models y = k + sensor noise (so uses R)
            R_w = R_i if opts.likelihood == "soft" else R
            if opts.likelihood_cov == "S":
                if np.all(np.isfinite(H)) and np.all(np.isfinite(p.kalman.Sigma)):
                    cov = H @ p.kalman.Sigma @ H.T + R_w
                else:
                    # Non-finite Jacobian/Sigma: treat this particle as "unobservable rather than broken"
                    # (same posture as fim.py) and fall back to sensor-noise-only weighting.
                    cov = R_w
                    self.n_nonfinite_H += 1
            else:
                cov = R_w

            if opts.likelihood == "soft":
                log_lik[i] = _gaussian_log_likelihood(measured_occupation - predicted, cov)
                continue

            if candidates.shape[0] == 1:
                residual = measured_occupation - candidates[0]
                log_lik[i] = _gaussian_log_likelihood(residual, cov)
                continue

            log_lik_per_candidate = np.array([
                _gaussian_log_likelihood(measured_occupation - c, cov) for c in candidates
            ])
            m = log_lik_per_candidate.max()
            log_lik[i] = m + np.log(np.sum(local_w * np.exp(log_lik_per_candidate - m)))

        if target_ess_frac is not None and opts.tempering == "single":
            beta = _find_tempering_beta(
                log_prior_weights, log_lik, target_ess=target_ess_frac * self.n_particles
            )
        else:
            beta = 1.0
        self.last_beta = beta

        log_weights = log_prior_weights + beta * log_lik
        log_weights -= log_weights.max()
        new_weights = np.exp(log_weights)
        new_weights /= new_weights.sum()
        for p, w in zip(self.particles, new_weights):
            p.weight = w

        pred_override = [None] * self.n_particles
        if opts.kalman_noise in ("ut_diag", "ut_slr"):
            from sigma_points import unscented_moments
            mus = np.stack([p.kalman.mu for p in self.particles])
            Sigs = np.stack([p.kalman.Sigma for p in self.particles])
            m = unscented_moments(mus, Sigs, np.round(np.stack(preds)),
                                  np.stack([np.log(np.diag(e._Cdd)) for e in built_envs]), vg, kT=kT,
                                  m1=self.particles[0].kalman.E_cm_intra1, m2=self.particles[0].kalman.E_cm_intra2)
            for i in range(self.n_particles):
                if not m["ok"][i] or not np.all(np.isfinite(m["EBern"][i])):
                    self.n_ut_fallback += 1
                    Rs[i] = R + np.diag(np.diag(m["EBern"][i])) if np.all(np.isfinite(m["EBern"][i])) else R
                    continue
                EB = np.diag(np.diag(m["EBern"][i]))                          # marginal per-dot Bernoulli variance, belief-averaged
                if opts.kalman_noise == "ut_diag":
                    Rs[i] = R + EB                                            # A: EKF gain at mu, only the Bernoulli term changes
                else:
                    Hb = m["Hbar"][i]
                    Om = m["Pyy"][i] - Hb @ Sigs[i] @ Hb.T                    # linearisation-error covariance, projected to PSD
                    ev, U = np.linalg.eigh(0.5 * (Om + Om.T)); Om = (U * np.maximum(ev, 0.0)) @ U.T
                    Hs[i], Rs[i], pred_override[i] = Hb, R + EB + Om, m["ybar"][i]     # B: statistical linearisation

        if self.record_nis:
            self.nis_log.append(self._nis_record(measured_occupation, preds, pred_override, Hs, Rs))

        for p, env, H, R_i, pov in zip(self.particles, built_envs, Hs, Rs, pred_override):
            res = p.kalman.update(measured_occupation, vg, R_i, T=T, env=env, H=H, predicted=pov,
                                  damped=(opts.kalman_update == 'damped'),
                                  gate=(13.2767 if opts.kalman_update == 'gated' else None))
            self.n_updates += 1
            if not res.accepted:
                if res.n_backoffs == 0:
                    self.n_gated += 1
                else:
                    self.n_rejected += 1

    def _nis_record(self, measured, preds, pred_override, Hs, Rs) -> dict:
        """Weighted-over-particles decomposition of the Kalman innovation along the eigen-directions of S = H Sigma H^T + R_i.
        contrib[k] = (u_k^T nu)^2 / lambda_k for eigenvalues ascending (index 0 = smallest-variance direction, i.e. the one the sensor
        noise alone controls when H has no authority there). outside = share of |nu|^2 outside the column space of H."""
        w = np.array([p.weight for p in self.particles]); w = w / w.sum()
        contrib = np.zeros(4); nis_i = np.zeros(self.n_particles); outside = np.zeros(self.n_particles); lr = np.zeros(self.n_particles)
        for i, p in enumerate(self.particles):
            pred = pred_override[i] if pred_override[i] is not None else preds[i]
            nu = measured - pred
            S = Hs[i] @ p.kalman.Sigma @ Hs[i].T + Rs[i]
            if not (np.all(np.isfinite(S)) and np.all(np.isfinite(nu))):
                nis_i[i] = np.nan; outside[i] = np.nan; lr[i] = np.nan; contrib += w[i] * np.nan; continue
            ev, U = np.linalg.eigh(0.5 * (S + S.T)); ev = np.maximum(ev, 1e-300)
            c = (U.T @ nu) ** 2 / ev
            contrib += w[i] * c; nis_i[i] = c.sum(); lr[i] = np.log10(ev[-1] / ev[0])
            Uh, sh, _ = np.linalg.svd(Hs[i], full_matrices=False)
            B = Uh[:, sh > 1e-8 * max(sh.max(), 1e-300)] if sh.max() > 0 else np.zeros((4, 0))
            outside[i] = float(np.sum((nu - B @ (B.T @ nu)) ** 2) / max(np.sum(nu ** 2), 1e-300))
        fin = np.isfinite(nis_i)
        return {"contrib": contrib.tolist(), "nis_w": float(np.nansum(w * nis_i)), "nis_max": float(np.nanmax(nis_i)) if fin.any() else float("nan"),
                "share_gt_gate": float(np.sum(w[fin] * (nis_i[fin] > 13.2767))), "log10_eig_ratio_w": float(np.nansum(w * lr)),
                "outside_w": float(np.nansum(w * outside)), "n_nonfinite": int((~fin).sum())}

    def effective_sample_size(self) -> float:
        weights = np.array([p.weight for p in self.particles])
        return float(1.0 / np.sum(weights ** 2))

    def resample(self, rng, *, mu_jitter_scale=0.1, max_jitter_backoffs=5) -> None:
        weights = np.array([p.weight for p in self.particles])
        n = self.n_particles
        positions = (np.arange(n) + rng.uniform()) / n
        cumsum = np.cumsum(weights)
        cumsum[-1] = 1.0
        indices = np.searchsorted(cumsum, positions)

        new_particles = []
        for idx in indices:
            src = self.particles[idx]
            new_kalman = ParticleKalmanFilter(
                mu=src.kalman.mu.copy(), Sigma=src.kalman.Sigma.copy(),
                E_cm_intra1=src.kalman.E_cm_intra1, E_cm_intra2=src.kalman.E_cm_intra2,
                max_backoffs=src.kalman.max_backoffs,
            )
            new_particles.append(OccupationParticle(kalman=new_kalman, weight=1.0 / n))

        ens_cov = None
        if self.options.resample_kernel == "ensemble":
            mus_old = np.stack([q.kalman.mu for q in self.particles])
            mean_old = weights @ mus_old
            dev = mus_old - mean_old
            ens_cov = (dev * weights[:, None]).T @ dev
            n_x = N_PARAMS
            h = (4.0 / (n_x + 2)) ** (1.0 / (n_x + 4)) * n ** (-1.0 / (n_x + 4))
            ens_cov = (h ** 2) * ens_cov + 1e-12 * np.eye(N_PARAMS)
        if mu_jitter_scale is not None:
            for p in new_particles:
                jitter_cov = ens_cov if ens_cov is not None else mu_jitter_scale * p.kalman.Sigma
                scale = 1.0
                for attempt in range(max_jitter_backoffs + 1):
                    perturbation = rng.multivariate_normal(np.zeros(N_PARAMS), scale * jitter_cov)
                    candidate_mu = p.kalman.mu + perturbation
                    candidate_params = _vec_to_params_for_feasibility(
                        candidate_mu, E_cm_intra1=p.kalman.E_cm_intra1, E_cm_intra2=p.kalman.E_cm_intra2,
                    )
                    try:
                        QArrayEnv(candidate_params)
                        p.kalman.mu = candidate_mu
                        break
                    except Exception:
                        scale *= 0.5
        self.particles = new_particles

    def weighted_mean_mu(self) -> np.ndarray:
        weights = np.array([p.weight for p in self.particles])
        mus = np.stack([p.kalman.mu for p in self.particles])
        return weights @ mus

    def mixture_covariance(self) -> np.ndarray:
        """Law of total covariance: sum_i w_i Sigma_i + Cov_w[mu_i]. The
        covariance of the filter's FULL reported belief over theta (what a
        calibration check should be scored against)."""
        w = np.array([p.weight for p in self.particles])
        mus = np.stack([p.kalman.mu for p in self.particles])
        mean = w @ mus
        dev = mus - mean
        between = (dev * w[:, None]).T @ dev
        within = sum(wi * p.kalman.Sigma for wi, p in zip(w, self.particles))
        return within + between

    def within_particle_covariance(self, scale=DEFAULT_SCALE) -> float:
        weights = np.array([p.weight for p in self.particles])
        Sigma_avg = np.zeros((N_PARAMS, N_PARAMS))
        for w, p in zip(weights, self.particles):
            Sigma_avg += w * p.kalman.Sigma
        return normalized_logdet(Sigma_avg, scale=scale)

    def between_particle_covariance(self, scale=DEFAULT_SCALE) -> float:
        weights = np.array([p.weight for p in self.particles])
        mus = np.stack([p.kalman.mu for p in self.particles])
        grand_mean = weights @ mus
        deviations = mus - grand_mean
        Cov_between = (deviations * weights[:, None]).T @ deviations
        return normalized_logdet(Cov_between, scale=scale)
