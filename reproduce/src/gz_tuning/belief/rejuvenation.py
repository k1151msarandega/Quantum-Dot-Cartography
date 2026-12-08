# src/gz_tuning/belief/rejuvenation.py
"""Resample-move rejuvenation of the particle belief (used inside the acquisition loop by claim1_rmse.py --rejuv ...).
At a checkpoint: one theta draw per particle from N(mu_i, Sigma_i) (weights respected), exact-likelihood random-walk Metropolis sweeps on
posterior(theta | all readings so far) (alternating a cloud-scale and an inflated global proposal), then mu_i = moved sample, Sigma_i = LAMBDA * sample covariance,
equal weights 1/M.  A moved particle the simulator cannot build reverts to its pre-move mean.  The likelihood used by the moves takes the filter's ASSUMED temperature and E_cm (defaults 100 and 0.3 = the truth; the mismatch study changes them together with the filter's own assumptions).  Requires that the stored readings are ALL the readings (no Phase 0).
Same logic as experiment/rejuvenate_replay.py (the offline A/B)."""
import numpy as np
import ref_sampler as RS
from qarray_env import QArrayEnv

LAMBDA = 0.25

def rejuvenate(pf, vgs, ys, rng, scale_prior=2.0, sweeps=24, kalman_off=False, T=100.0, E_cm=0.3, sigma=0.05):
    w = np.array([p.weight for p in pf.particles], float); w /= w.sum(); M = len(w)
    idx = rng.choice(M, M, p=w); th = np.empty((M, 5)); mu0 = np.stack([pf.particles[i].kalman.mu.copy() for i in idx])
    for k, i in enumerate(idx):
        mu, S = pf.particles[i].kalman.mu, pf.particles[i].kalman.Sigma
        try: th[k] = rng.multivariate_normal(mu, S)
        except Exception: th[k] = mu
    good = np.isfinite(RS.prior_logpdf(th, scale_prior)) & (th[:, 4] > 0) & (th[:, :4] > 0).all(axis=1)
    th = np.where(good[:, None], th, mu0)
    ll = RS.loglik(th, vgs, ys, T=T, sigma=sigma, m1=E_cm, m2=E_cm); lpri = RS.prior_logpdf(th, scale_prior); acc_tot = 0.0; scale = 0.5
    _, sdp, _ = RS.prior_spec(scale_prior); glob_sd = np.array([*sdp, 0.04 * scale_prior])
    for sw in range(sweeps):
        if sw % 2 == 0:
            L = np.linalg.cholesky((2.38 ** 2 / 5) * scale * (np.cov(th.T) + np.diag((1e-6 * glob_sd) ** 2))); step = rng.standard_normal((M, 5)) @ L.T
        else:
            step = 0.15 * glob_sd * rng.standard_normal((M, 5))
        prop = th + step; lp2 = RS.prior_logpdf(prop, scale_prior); ok = np.isfinite(lp2) & (prop[:, 4] > 0) & (prop[:, :4] > 0).all(axis=1)
        ll2 = RS.loglik(prop, vgs, ys, T=T, sigma=sigma, m1=E_cm, m2=E_cm); ll2[~ok] = -np.inf
        a = (np.log(rng.random(M)) < (ll2 - ll) + (lp2 - lpri)) & np.isfinite(ll2); th[a], ll[a], lpri[a] = prop[a], ll2[a], lp2[a]; acc_tot += a.mean()
        if sw % 2 == 0: scale *= float(np.exp(np.clip(a.mean() - 0.25, -0.5, 0.5)))
    cov = LAMBDA * (np.cov(th.T) + np.diag((1e-6 * glob_sd) ** 2)); nrev = 0
    if kalman_off: cov = np.diag((1e-4 * glob_sd) ** 2)                              # ablation: point particles, no per-particle Gaussian
    for k, p in enumerate(pf.particles):
        p.kalman.mu = th[k].copy(); p.kalman.Sigma = cov.copy(); p.weight = 1.0 / M
        try: QArrayEnv(p.kalman.params)
        except Exception: p.kalman.mu = mu0[k].copy(); nrev += 1
    return acc_tot / sweeps, nrev
