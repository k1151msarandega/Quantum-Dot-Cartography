# src/gz_tuning/belief/sigma_points.py
"""
Unscented (sigma-point) moments of the occupation outcome under a particle's OWN Gaussian belief N(mu, Sigma).

Why: the EKF evaluates the observation model at the particle mean. Where the outcome is a saturated step in theta
(a plateau) a particle whose Gaussian straddles a charge-transition boundary reports ~zero Jacobian and ~zero Bernoulli
variance, so it neither updates nor admits uncertainty. Averaging over the particle's own belief fixes both:

  law of total variance for one measurement k (integer occupation vector), theta ~ N(mu, Sigma):
      Cov(k) = E_theta[ Cov(k | theta) ]  +  Cov_theta( f(theta) ),      f(theta) = E[k | theta]
               ^ "Bernoulli" term, averaged        ^ parameter-uncertainty term (the EKF's H Sigma H^T when linear)
  so the averaged Bernoulli term is added to H Sigma H^T WITHOUT double counting (the Var(f) part lives only in the second term).

Variants (selected by ModelOptions.kalman_noise):
  "ut_diag"  A: EKF Jacobian at mu, noise R + diag( E_theta[Cov(k|theta)] )      (only the Bernoulli variance changes)
  "ut_slr"   B: statistical linearisation: H_bar = Cov(theta, f) Sigma^-1 (Stein / moment matching), predicted mean f_bar,
                noise R + diag(E[Bern]) + Omega, Omega = Cov(f) - H_bar Sigma H_bar^T  (>= 0; the linearisation-error covariance)
                so S = Cov(f) + R + E[Bern] and the Joseph update reproduces the unscented Kalman update.

Per-theta outcome model: Boltzmann weights P_k(theta) = softmax(-F_k(theta; v)/kT) over the 3^4 neighbourhood of the particle's own
base occupation, F_k = (k - Cgd v)^T Cdd^-1 (k - Cgd v) with (Cdd^-1, Cgd) from the same self-capacitance solve the simulator uses.
"""
from __future__ import annotations

import itertools
from functools import lru_cache

import os
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from qarray_jax import _maxwell_form, solve_c_self_jax

_NEIGH = np.array(list(itertools.product((-1, 0, 1), repeat=4)), dtype=np.float64)   # (81,4)


def sigma_points(mu: np.ndarray, Sigma: np.ndarray, kappa: float = 1.0):
    """Scaled-symmetric unscented points of N(mu, Sigma): (2n+1, n) points and weights (sum 1)."""
    n = mu.shape[0]
    ev, U = np.linalg.eigh(0.5 * (Sigma + Sigma.T))
    L = U * np.sqrt(np.maximum(ev, 0.0))[None, :]                 # Sigma = L L^T
    c = np.sqrt(n + kappa)
    pts = np.vstack([mu[None], mu[None] + c * L.T, mu[None] - c * L.T])
    w = np.full(2 * n + 1, 0.5 / (n + kappa)); w[0] = kappa / (n + kappa)
    return pts, w


# Values only (no gradients are taken through these solves). A fixed number of Newton steps in log-space from the particle's own
# solved geometry (the sigma points are near it) is far cheaper under vmap than the Levenberg-Marquardt routine, whose batched
# while-loop runs until its slowest member converges. A residual check marks any non-converged point as not ok (caller falls back).
from jax import lax
from qarray_jax import _residual_logspace

_NEWTON_STEPS = 8


def _newton_log_c_self(log_x0, E_c, cx, a1, a2, m1, m2):
    res = lambda l: _residual_logspace(l, E_c, cx, a1, a2, m1, m2)

    def step(l, _):
        J = jax.jacfwd(res)(l)
        return l - jnp.linalg.solve(J, res(l)), None
    l, _ = lax.scan(step, log_x0, None, length=_NEWTON_STEPS)
    return l, jnp.max(jnp.abs(res(l)))


def _geom(theta, log_x0, m1, m2):
    E1, E2, a1, a2, cx = theta
    l, r = _newton_log_c_self(log_x0, jnp.array([E1, E1, E2, E2]), cx, a1, a2, m1, m2)
    c_self = jnp.exp(l)
    cinv, cgd = _maxwell_form(c_self, cx, a1, a2, m1, m2)
    bad = ~(r < 1e-8)                                         # also catches NaN
    return jnp.where(bad, jnp.nan, cinv), jnp.where(bad, jnp.nan, jnp.diag(cgd))


def _geom_lm(theta, log_x0, m1, m2):
    """Tight Levenberg-Marquardt geometry (the simulator's own solver); used only for particles where the Newton path did not converge."""
    E1, E2, a1, a2, cx = theta
    c_self = solve_c_self_jax(jnp.array([E1, E1, E2, E2]), cx, a1, a2, m1, m2, log_x0)
    cinv, cgd = _maxwell_form(c_self, cx, a1, a2, m1, m2)
    return cinv, jnp.diag(cgd)


@lru_cache(maxsize=None)
def _geom_batch_lm(m1: float, m2: float):
    return jax.jit(jax.vmap(lambda th, lx: _geom_lm(th, lx, m1, m2)))


@lru_cache(maxsize=None)
def _geom_batch(m1: float, m2: float):
    return jax.jit(jax.vmap(lambda th, lx: _geom(th, lx, m1, m2)))


def unscented_moments(mus, Sigmas, base_states, log_x0s, vg, *, kT, m1, m2, kappa=1.0):
    """Moments for N particles in ONE batched geometry solve.
    mus (N,5), Sigmas (N,5,5), base_states (N,4) integer base occupation, log_x0s (N,4).
    Returns dict of arrays + `ok` (N,) bool (False -> caller should fall back to the EKF for that particle):
      ybar (N,4), Pyy (N,4,4), Pxy (N,5,4), Hbar (N,4,5), EBern (N,4,4)."""
    N, n = mus.shape
    P = 2 * n + 1
    pts = np.empty((N, P, n)); W = None
    for i in range(N):
        pts[i], W = sigma_points(mus[i], Sigmas[i], kappa)
    # feasibility: shrink an offset (never the centre) so E_c, alpha stay >= 25% of the particle mean; the moments below use the points
    # actually evaluated and the regression uses their own effective covariance, so the statistics stay self-consistent.
    n_shrunk = 0
    for i in range(N):
        for j in range(1, P):
            d = pts[i, j] - mus[i]; s = 1.0
            for q in range(4):
                lb = 0.25 * mus[i, q]
                if mus[i, q] + d[q] < lb and d[q] < 0:
                    s = min(s, (mus[i, q] - lb) / (-d[q]))
            if s < 1.0:
                pts[i, j] = mus[i] + s * d; n_shrunk += 1
    flat = pts.reshape(N * P, n)
    lx = np.repeat(log_x0s, P, axis=0)
    with np.errstate(all="ignore"):
        cinv, cgd = _geom_batch(float(m1), float(m2))(jnp.asarray(flat), jnp.asarray(lx))
    cinv = np.array(cinv).reshape(N, P, 4, 4); cgd = np.array(cgd).reshape(N, P, 4)
    redo = ~(np.all(np.isfinite(cinv), axis=(1, 2, 3)) & np.all(np.isfinite(cgd), axis=(1, 2)))
    if redo.any():                                                    # rare: Newton did not converge for some point of these particles
        for j in np.where(redo)[0]:                                   # ONE particle (P points) per call: constant shape -> compiled once
            with np.errstate(all="ignore"):
                ci2, cg2 = _geom_batch_lm(float(m1), float(m2))(jnp.asarray(pts[j]), jnp.asarray(np.repeat(log_x0s[j][None], P, axis=0)))
            cinv[j] = np.asarray(ci2); cgd[j] = np.asarray(cg2)
    ok = np.all(np.isfinite(cinv), axis=(1, 2, 3)) & np.all(np.isfinite(cgd), axis=(1, 2)) & np.all(pts[:, :, 2:4] > 0, axis=(1, 2))
    # Geometry must satisfy the device specification diag(Cdd^-1) = [E_c1, E_c1, E_c2, E_c2].  For far sigma points (large E_c, 2x-width priors)
    # the device is infeasible (the simulator cannot build it) and Newton/LM return a finite but WRONG geometry.  UT_FEASIBILITY (env var):
    #   "none"     : old behaviour (finite = ok)                              -> results before the geometry check
    #   "fallback" : particles with any wrong sigma-point geometry take the EKF fallback
    #   "shrink"   : the offending sigma-point offsets are halved (up to 8 times) until the geometry is correct; leftovers take the EKF fallback
    mode = os.environ.get("UT_FEASIBILITY", "shrink")
    if mode != "none":
        tgt = lambda q: np.stack([q[:, :, 0], q[:, :, 0], q[:, :, 1], q[:, :, 1]], axis=-1)
        def resid_of(ci, q):
            with np.errstate(invalid="ignore"):
                return np.abs(np.einsum("npii->npi", ci) - tgt(q)).max(axis=2)                   # (N,P)
        resid = resid_of(cinv, pts)
        if mode == "shrink":
            for _ in range(8):
                badp = np.where(~(resid < 1e-6).all(axis=1) & np.isfinite(pts).all(axis=(1, 2)))[0]
                if len(badp) == 0: break
                for i in badp:
                    badj = ~(resid[i] < 1e-6); badj[0] = False                                   # the centre is never moved
                    pts[i, badj] = mus[i] + 0.5 * (pts[i, badj] - mus[i])
                    with np.errstate(all="ignore"):
                        ci2, cg2 = _geom_batch_lm(float(m1), float(m2))(jnp.asarray(pts[i]), jnp.asarray(np.repeat(log_x0s[i][None], P, axis=0)))
                    cinv[i] = np.asarray(ci2); cgd[i] = np.asarray(cg2)
                resid = resid_of(cinv, pts)
        ok &= (resid < 1e-6).all(axis=1)
    cinv = np.where(ok[:, None, None, None], cinv, np.eye(4)); cgd = np.where(ok[:, None, None], cgd, 0.06)
    states = np.asarray(base_states, float)[:, None, :] + _NEIGH[None]                             # (N,81,4)
    valid = np.all(states >= 0, axis=2)                                                           # negative occupations do not exist
    a = cgd * np.asarray(vg, float)[None, None, :]                                               # (N,P,4)  Cgd v (Cgd diagonal)
    diff = states[:, None, :, :] - a[:, :, None, :]                                               # (N,P,81,4)
    F = np.einsum("npkj,npkj->npk", np.einsum("npki,npij->npkj", diff, cinv, optimize=True), diff)
    F = np.where(valid[:, None, :], F, np.inf)
    z = -(F - F.min(axis=2, keepdims=True)) / kT
    Pk = np.exp(z); Pk /= Pk.sum(axis=2, keepdims=True)                                           # (N,P,81)
    f = np.einsum("npk,nki->npi", Pk, states)                                                     # (N,P,4)  E[k | theta_j]
    dk = states[:, None, :, :] - f[:, :, None, :]
    Bern = np.einsum("npk,npki,npkj->npij", Pk, dk, dk)                                           # (N,P,4,4)  Cov(k | theta_j)
    ybar = np.einsum("p,npi->ni", W, f)
    df = f - ybar[:, None, :]
    dth = pts - mus[:, None, :]
    Pyy = np.einsum("p,npi,npj->nij", W, df, df)
    Pxy = np.einsum("p,npi,npj->nij", W, dth, df)                                                 # (N,5,4)
    EB = np.einsum("p,npij->nij", W, Bern)
    Hbar = np.zeros((N, 4, n))
    for i in range(N):
        if ok[i]:
            Seff = np.einsum("p,pi,pj->ij", W, dth[i], dth[i])                                    # covariance of the points actually used
            Hbar[i] = np.linalg.solve(Seff + 1e-14 * np.eye(n), Pxy[i]).T
    why = {"alpha_nonpos": np.any(pts[:, :, 2:4] <= 0, axis=(1, 2)), "geom_nonfinite": ~(np.all(np.isfinite(np.asarray(cinv).reshape(N, P, 4, 4)), axis=(1, 2, 3)))}
    return {"why": why, "n_shrunk": n_shrunk, "ybar": ybar, "Pyy": Pyy, "Pxy": Pxy, "Hbar": Hbar, "EBern": EB, "ok": ok}
