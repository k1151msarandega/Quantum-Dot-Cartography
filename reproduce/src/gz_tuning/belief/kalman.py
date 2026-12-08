# src/gz_tuning/belief/kalman.py
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qarray_env import (
    DeviceParams,
    InfeasibleDeviceParamsError,
    QArrayEnv,
    TRACKED_PARAM_FIELDS,
)
from qarray_jax import jax_observation_jacobian

N_PARAMS = len(TRACKED_PARAM_FIELDS)

DEFAULT_SCALE = np.array([1.0, 1.0, 0.05, 0.05, 0.05])


def params_to_vector(params: DeviceParams) -> np.ndarray:
    return np.array([getattr(params, f) for f in TRACKED_PARAM_FIELDS], dtype=np.float64)


def vector_to_params(vec, *, E_cm_intra1: float, E_cm_intra2: float) -> DeviceParams:
    kwargs = dict(zip(TRACKED_PARAM_FIELDS, vec))
    return DeviceParams(E_cm_intra1=E_cm_intra1, E_cm_intra2=E_cm_intra2, **kwargs)


def normalized_logdet(Sigma_raw, scale=DEFAULT_SCALE, *, tol: float = 1e-10) -> float:
    Sigma_raw = np.asarray(Sigma_raw, dtype=np.float64)
    eigvals = np.linalg.eigvalsh(Sigma_raw)
    if np.any(eigvals < -tol):
        raise ValueError(
            f"Sigma_raw is not positive semi-definite (min eigenvalue={eigvals.min():.3e})"
        )
    eigvals_floored = np.maximum(eigvals, tol)
    logdet_raw = np.sum(np.log(eigvals_floored))
    return float(logdet_raw - 2.0 * np.sum(np.log(scale)))


@dataclass
class KalmanUpdateResult:
    accepted: bool
    n_backoffs: int
    innovation: np.ndarray


@dataclass
class ParticleKalmanFilter:
    mu: np.ndarray
    Sigma: np.ndarray
    E_cm_intra1: float
    E_cm_intra2: float
    max_backoffs: int = 5

    def __post_init__(self) -> None:
        self.mu = np.asarray(self.mu, dtype=np.float64)
        self.Sigma = np.asarray(self.Sigma, dtype=np.float64)
        if self.mu.shape != (N_PARAMS,):
            raise ValueError(f"mu must have shape ({N_PARAMS},), got {self.mu.shape}")
        if self.Sigma.shape != (N_PARAMS, N_PARAMS):
            raise ValueError(f"Sigma must have shape ({N_PARAMS},{N_PARAMS}), got {self.Sigma.shape}")

    @property
    def params(self) -> DeviceParams:
        return vector_to_params(self.mu, E_cm_intra1=self.E_cm_intra1, E_cm_intra2=self.E_cm_intra2)

    def predict(self, Q=None) -> None:
        if Q is not None:
            self.Sigma = self.Sigma + Q

    def jacobian(self, vg, *, T: float, env=None) -> np.ndarray:
        """Analytic (JAX autodiff) observation Jacobian at this particle's
        current mean. Factored out of update() so the particle filter can
        compute H ONCE per particle per measurement and share it between the
        innovation-covariance weighting (S = H Sigma H^T + R) and the Kalman
        update itself."""
        current_env = env if env is not None else QArrayEnv(self.params)
        x0_base = np.diag(current_env._Cdd).copy()
        return jax_observation_jacobian(self.params, np.asarray(vg, dtype=np.float64),
                                        T=T, log_x0=np.log(x0_base))

    def update(self, measured_occupation, vg, R, *, T: float = 0.05, env=None, H=None,
               damped: bool = False, gate: float | None = None, predicted=None) -> KalmanUpdateResult:
        measured_occupation = np.asarray(measured_occupation, dtype=np.float64)
        vg = np.asarray(vg, dtype=np.float64)

        current_params = self.params
        current_env = env if env is not None else QArrayEnv(current_params)
        if H is None:
            H = self.jacobian(vg, T=T, env=current_env)
        if predicted is None:
            predicted = current_env.soft_prediction(vg, T=T)
        innovation_full = measured_occupation - predicted

        S = H @ self.Sigma @ H.T + R
        if gate is not None:
            nis = float(innovation_full @ np.linalg.solve(S, innovation_full))
            if nis > gate:
                return KalmanUpdateResult(False, 0, innovation_full)
        K = self.Sigma @ H.T @ np.linalg.inv(S)

        n_backoffs = 0
        scale = 1.0
        if damped:
            R_inv = np.linalg.inv(R)
            Sigma_inv = np.linalg.pinv(self.Sigma, rcond=1e-12)
            J0 = 0.5 * float(innovation_full @ R_inv @ innovation_full)
        while True:
            mu_candidate = self.mu + scale * (K @ innovation_full)
            candidate_params = vector_to_params(
                mu_candidate, E_cm_intra1=self.E_cm_intra1, E_cm_intra2=self.E_cm_intra2
            )
            reject = False
            if not np.all(np.isfinite(mu_candidate)):
                reject = True
            else:
                try:
                    cand_env = QArrayEnv(candidate_params)
                    if damped:
                        resid = measured_occupation - cand_env.soft_prediction(vg, T=T)
                        d = mu_candidate - self.mu
                        J1 = 0.5 * float(resid @ R_inv @ resid) + 0.5 * float(d @ Sigma_inv @ d)
                        reject = not (J1 < J0)
                except InfeasibleDeviceParamsError:
                    reject = True
            if not reject:
                break
            n_backoffs += 1
            if n_backoffs > self.max_backoffs:
                return KalmanUpdateResult(False, n_backoffs, innovation_full)
            scale *= 0.5

        self.mu = mu_candidate
        I_KH = np.eye(N_PARAMS) - K @ H
        Sigma_candidate = I_KH @ self.Sigma @ I_KH.T + K @ R @ K.T
        if not np.all(np.isfinite(Sigma_candidate)):
            return KalmanUpdateResult(True, n_backoffs, scale * innovation_full)
        self.Sigma = Sigma_candidate
        return KalmanUpdateResult(True, n_backoffs, scale * innovation_full)
