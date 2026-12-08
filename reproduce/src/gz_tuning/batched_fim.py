# src/gz_tuning/batched_fim.py
"""
Batched observation Jacobians and Fisher-information acquisition.

Placement in the repo: src/gz_tuning/batched_fim.py   (new; optional drop-in for the per-(particle, candidate) loop in fim.py)

Why: profiling shows ~94% of an active step is acquisition, almost all of it 6720 separate jax_observation_jacobian calls
(N particles x K candidates, ~3 ms each) per 8 steps. The expensive part (the Levenberg-Marquardt capacitance solve and its
implicit-diff Jacobian) does NOT depend on the gate voltage, so it is done ONCE PER PARTICLE; the voltage-dependent part is a
cheap vmapped Jacobian over all K candidates. The two are combined with the exact chain rule

    H[n,k] = d pred / d theta = (d pred / d cdd_inv)(d cdd_inv / d theta) + (d pred / d cgd_diag)(d cgd_diag / d theta)

which is the same computation graph jax_observation_jacobian differentiates (cdd_inv and the diagonal of cgd are the only
theta-dependent inputs of _ground_state_open_0d), so results agree to floating-point rounding.
"""
from __future__ import annotations

import jax
jax.config.update("jax_enable_x64", True)
from functools import lru_cache

import jax.numpy as jnp
import numpy as np

from kalman import DEFAULT_SCALE, normalized_logdet
from fim import _kalman_posterior_covariance
from qarray.jax_implementations.default_jax.open import _ground_state_open_0d
from qarray_jax import _maxwell_form, solve_c_self_jax

_KB_EV_PER_K = 8.617333262145e-5


def _geometry(theta, log_x0, m1, m2):
    """theta=(E_c1,E_c2,a1,a2,C_cross) -> (cdd_inv (4,4), cgd_diag (4,)), exactly as _full_predict builds them."""
    E1, E2, a1, a2, cx = theta
    c_self = solve_c_self_jax(jnp.array([E1, E1, E2, E2]), cx, a1, a2, m1, m2, log_x0)
    cinv, cgd = _maxwell_form(c_self, cx, a1, a2, m1, m2)
    return cinv, jnp.diag(cgd)


@lru_cache(maxsize=None)
def _geom_fn(m1: float, m2: float):
    f = lambda th, lx: _geometry(th, lx, m1, m2)
    return jax.jit(lambda th, lx: (f(th, lx), jax.jacobian(f, argnums=0)(th, lx)))


def _occ(cinv, cgd_diag, vg, kBT):
    return _ground_state_open_0d(vg, cgd=jnp.diag(cgd_diag), cdd_inv=cinv, T=kBT)


@lru_cache(maxsize=None)
def _cand_fn(kBT: float):
    g = jax.jacobian(lambda ci, cg, v: _occ(ci, cg, v, kBT), argnums=(0, 1))
    return jax.jit(jax.vmap(g, in_axes=(None, None, 0)))      # over the K candidate voltages


def batched_observation_jacobians(params_list, candidates, *, T, log_x0s=None) -> np.ndarray:
    """H of shape (N, K, 4, 5): d soft_prediction / d (E_c1,E_c2,alpha1,alpha2,C_cross) for every particle x candidate.
    params_list: list of DeviceParams (one per particle). log_x0s: optional per-particle log of the diagonal self-capacitance
    starting point (the same x0 hint jax_observation_jacobian takes); default = the library's own initial guess."""
    from qarray_jax import _log_c_self_x0
    cands = jnp.asarray(np.asarray(candidates, dtype=np.float64))
    kBT = float(_KB_EV_PER_K * T)
    out = []
    for n, p in enumerate(params_list):
        theta = jnp.array([p.E_c1, p.E_c2, p.alpha1, p.alpha2, p.cross_capacitance], dtype=jnp.float64)
        if log_x0s is None:
            lx = _log_c_self_x0(np.array([p.E_c1, p.E_c1, p.E_c2, p.E_c2]), p.alpha1, p.alpha2, p.E_cm_intra1, p.E_cm_intra2)
        else:
            lx = jnp.asarray(log_x0s[n], dtype=jnp.float64)
        (cinv, cgd), (dcinv, dcgd) = _geom_fn(float(p.E_cm_intra1), float(p.E_cm_intra2))(theta, lx)   # dcinv (4,4,5), dcgd (4,5)
        d_cinv, d_cgd = _cand_fn(kBT)(cinv, cgd, cands)                    # (K,4,4,4), (K,4,4)
        H = jnp.einsum("kiab,abj->kij", d_cinv, dcinv) + jnp.einsum("kia,aj->kij", d_cgd, dcgd)
        out.append(np.asarray(H))
    return np.stack(out)


def ig_fim_from_H(pf, H, R, *, scale=DEFAULT_SCALE) -> np.ndarray:
    """FIM information gain per candidate, weighting particles exactly like fim.compute_ig_fim. H: (N,K,4,5)."""
    N, K = H.shape[:2]
    ig = np.zeros(K)
    for n, p in enumerate(pf.particles):
        Sig = p.kalman.Sigma
        logdet_prior = normalized_logdet(Sig, scale=scale)
        if logdet_prior == -np.inf:
            continue
        for k in range(K):
            Hk = H[n, k]
            if not np.all(np.isfinite(Hk)):
                continue
            Sp = _kalman_posterior_covariance(Sig, Hk, R)
            if not np.all(np.isfinite(Sp)):
                continue
            ig[k] += p.weight * float(0.5 * (logdet_prior - normalized_logdet(Sp, scale=scale)))
    return ig
