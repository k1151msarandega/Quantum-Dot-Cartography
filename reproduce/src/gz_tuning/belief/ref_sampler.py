# src/gz_tuning/belief/ref_sampler.py
"""Reference posterior sampler: data-tempered SMC with random-walk Metropolis moves over theta=(E_c1,E_c2,alpha1,alpha2,C_cross).
It targets the EXACT posterior of the simulator's generative model (same prior as the benchmark's truth draws, same sampled readout
channel), so the filter's belief can be judged against the posterior it approximates, on the same stored readings.

Likelihood (per reading (vg, y); constants dropped):   sum_k P_k N(y; k, sigma^2 I)
  pred = soft occupation (qarray's ground_state_open_0d, as in the simulator);  candidates = floor(pred)+bits on the 'uncertain'
  dimensions (frac in (eps,1-eps)), round(pred) elsewhere (the simulator's local_candidate_states, eps=0.02);
  P_k ~ exp(-F_k/kT), F_k = (k - Cgd v)^T Cdd^-1 (k - Cgd v)  (the simulator's free_energy_at_candidates), kT = kB*T.
Prior: independent Gaussians for E_c1,E_c2,alpha1,alpha2 and the three-stratum Gaussian mixture for C_cross, truncated to the feasible set.
Feasibility here = the self-capacitance Newton/LM solve converges and E_c, alpha > 0 (the simulator additionally lets QArray reject some
devices; check_feasibility() measures how often the two rules disagree on prior draws).
Run from the experiment directory; imports geometry helpers from sigma_points and batched_fim."""
from __future__ import annotations

import jax
jax.config.update("jax_enable_x64", True)
import itertools
from functools import lru_cache

import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp as np_lse

import sigma_points as SP
from batched_fim import _occ
from qarray_jax import _log_c_self_x0

KB = 8.617333262145e-5
BITS = jnp.asarray(np.array(list(itertools.product((0, 1), repeat=4)), float))      # (16,4)


# ------------------------------------------------------------------ geometry and likelihood
def _x0(thetas, m1, m2):
    """Library default starting point (qarray_jax._log_c_self_x0), vectorised over thetas: log(max(1/E_c - alpha_sum - E_cm_sum, 1e-6))."""
    th = np.asarray(thetas, float); E = th[:, [0, 0, 1, 1]]; al = th[:, [2, 2, 3, 3]]; em = np.array([m1, m1, m2, m2])[None, :]
    return np.log(np.maximum(1.0 / E - al - em, 1e-6))


def _resid(cinv, thetas):
    tgt = np.stack([thetas[:, 0], thetas[:, 0], thetas[:, 1], thetas[:, 1]], axis=1)
    with np.errstate(invalid="ignore"):
        return np.abs(np.einsum("nii->ni", cinv) - tgt).max(axis=1)


def geometry(thetas, m1=0.3, m2=0.3):
    """(M,5) -> cinv (M,4,4), cgd_diag (M,4), ok (M,).  Newton from several starting points (the library's own guess, then constants), accepting the
    first solution whose E_c-constraint residual is < 1e-6.  ok=False means no start converged: the device is treated as infeasible
    (the simulator cannot build such devices; geom_ut_check.py shows the two agree).  C_cross must be > 0 (QArrayEnv rejects negative values)."""
    thetas = np.asarray(thetas, float); M = len(thetas)
    cinv = np.full((M, 4, 4), np.nan); cgd = np.full((M, 4), np.nan); todo = np.ones(M, bool)
    starts = [None] + [np.log(np.full(4, c)) for c in (0.3, 0.1, 1.0, 0.03, 3.0)]
    for st in starts:
        if not todo.any(): break
        idx = np.where(todo)[0]; th = thetas[idx]
        lx = _x0(th, m1, m2) if st is None else np.tile(st, (len(idx), 1))
        pad = (-len(idx)) % 64                                                   # fixed batch shapes -> no recompilation
        thp = np.vstack([th, np.repeat(th[:1], pad, axis=0)]); lxp = np.vstack([lx, np.repeat(lx[:1], pad, axis=0)])
        with np.errstate(all="ignore"):
            ci, cg = SP._geom_batch(float(m1), float(m2))(jnp.asarray(thp), jnp.asarray(lxp))
        ci, cg = np.array(ci)[: len(idx)], np.array(cg)[: len(idx)]
        good = np.all(np.isfinite(ci), axis=(1, 2)) & (_resid(np.where(np.isfinite(ci), ci, 0.0), th) < 1e-6)
        cinv[idx[good]], cgd[idx[good]] = ci[good], cg[good]; todo[idx[good]] = False
    ok = ~todo & (thetas[:, :4] > 0).all(axis=1) & (thetas[:, 4] > 0) & np.all(np.isfinite(cgd), axis=1) & (np.nan_to_num(cgd) > 0).all(axis=1)
    return np.where(ok[:, None, None], cinv, np.eye(4)), np.where(ok[:, None], cgd, 0.06), ok


@lru_cache(maxsize=None)
def _ll_fn(kT: float, sigma: float, eps: float = 0.02):
    s2 = sigma ** 2

    def one_reading(cinv, cgd, vg, y):
        pred = _occ(cinv, cgd, vg, kT)
        fl = jnp.floor(pred); frac = pred - fl; unc = (frac > eps) & (frac < 1 - eps)
        cand = jnp.where(unc[None, :], fl[None, :] + BITS, jnp.round(pred)[None, :])        # (16,4)
        keep = jnp.all(unc[None, :] | (BITS == 0), axis=1)                                    # drop duplicate candidates
        a = cgd * vg; d = cand - a[None, :]
        F = jnp.einsum("ki,ij,kj->k", d, cinv, d)
        lp = jnp.where(keep, -F / kT, -jnp.inf); lp = lp - jax.scipy.special.logsumexp(lp)
        ll = lp - 0.5 * jnp.sum((y[None, :] - cand) ** 2, axis=1) / s2
        return jax.scipy.special.logsumexp(jnp.where(keep, ll, -jnp.inf))

    def one_theta(cinv, cgd, vgs, ys):
        return jnp.sum(jax.vmap(lambda v, y: one_reading(cinv, cgd, v, y))(vgs, ys))

    return jax.jit(jax.vmap(one_theta, in_axes=(0, 0, None, None)))


def loglik(thetas, vgs, ys, *, T=100.0, sigma=0.05, m1=0.3, m2=0.3):
    """(M,) log-likelihood of all readings; -inf for infeasible thetas.  Batches are padded to a multiple of 64 so jit compiles once per data length."""
    thetas = np.asarray(thetas, float); M = len(thetas)
    cinv, cgd, ok = geometry(thetas, m1, m2); pad = (-M) % 64
    ci = np.concatenate([cinv, np.repeat(cinv[:1], pad, axis=0)]); cg = np.concatenate([cgd, np.repeat(cgd[:1], pad, axis=0)])
    ll = np.asarray(_ll_fn(float(KB * T), float(sigma))(jnp.asarray(ci), jnp.asarray(cg), jnp.asarray(vgs, float), jnp.asarray(ys, float)))[:M]
    return np.where(ok & np.isfinite(ll), ll, -np.inf)


# ------------------------------------------------------------------ prior
def prior_spec(scale):
    mean = np.array([2.0, 2.0, 0.06, 0.06]); sd = np.array([0.3, 0.3, 0.015, 0.015]) * scale
    strata = [(0.0, 0.01 * scale, 0.34), (0.05, 0.02 * scale, 0.33), (0.12, 0.03 * scale, 0.33)]
    return mean, sd, strata


def prior_logpdf(thetas, scale):
    mean, sd, strata = prior_spec(scale)
    lp = (-0.5 * ((thetas[:, :4] - mean) / sd) ** 2 - np.log(sd)).sum(axis=1)
    w = np.array([s[2] for s in strata]); w = w / w.sum()
    comp = np.stack([np.log(w[k]) - 0.5 * ((thetas[:, 4] - s[0]) / s[1]) ** 2 - np.log(s[1]) for k, s in enumerate(strata)])
    return lp + np_lse(comp, axis=0)


def prior_sample(M, scale, rng):
    mean, sd, strata = prior_spec(scale); out = []
    while sum(len(o) for o in out) < M:
        n = 2 * M; th = np.empty((n, 5)); th[:, :4] = mean + sd * rng.standard_normal((n, 4))
        w = np.array([s[2] for s in strata]); k = rng.choice(3, size=n, p=w / w.sum())
        th[:, 4] = np.array([s[0] for s in strata])[k] + np.array([s[1] for s in strata])[k] * rng.standard_normal(n)
        _, _, ok = geometry(th); out.append(th[ok])
    return np.concatenate(out)[:M]


# ------------------------------------------------------------------ SMC
def smc_posterior(vgs, ys, *, scale, M=1000, min_moves=4, max_moves=40, ess_target=0.7, seed=0, T=100.0, sigma=0.05, verbose=False):
    """Data-tempered SMC; returns (samples (M,5) equally weighted, info dict).  Random-walk Metropolis moves with an adaptive step size
    (shrinks/grows with the acceptance rate, persists across stages) and as many sweeps as needed (>= min_moves, <= max_moves) for 90% of the
    particles to have moved at least once, which keeps the cloud from collapsing on thin curved posteriors."""
    rng = np.random.default_rng(seed); th = prior_sample(M, scale, rng)
    ll = loglik(th, vgs, ys, T=T, sigma=sigma); lpri = prior_logpdf(th, scale); beta = 0.0; steps = 0; acc_all = []; step_scale = 0.5; n_sweeps = 0
    _, sdp, _ = prior_spec(scale); floor = np.diag((1e-6 * np.array([*sdp, 0.04 * scale])) ** 2)
    while beta < 1.0:
        def ess(b):
            w = (b - beta) * ll; w = np.exp(w - w.max()); return w.sum() ** 2 / (w ** 2).sum()
        lo, hi = beta, 1.0
        if ess(1.0) >= ess_target * M: nb = 1.0
        else:
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if ess(mid) >= ess_target * M: lo = mid
                else: hi = mid
            nb = lo if lo > beta else min(beta + 1e-7, 1.0)
        w = (nb - beta) * ll; w = np.exp(w - w.max()); w /= w.sum(); beta = nb
        idx = rng.choice(M, M, p=w); th, ll, lpri = th[idx], ll[idx], lpri[idx]           # multinomial resample
        moved = np.zeros(M, bool); acc = 0.0; sw = 0
        cov = np.cov(th.T) + floor
        while sw < max_moves and (sw < min_moves or moved.mean() < 0.9):
            L = np.linalg.cholesky((2.38 ** 2 / 5) * step_scale * cov)
            prop = th + rng.standard_normal((M, 5)) @ L.T
            lp2 = prior_logpdf(prop, scale); ok_p = np.isfinite(lp2) & (prop[:, 4] > 0) & (prop[:, :4] > 0).all(axis=1)
            ll2 = loglik(prop, vgs, ys, T=T, sigma=sigma); ll2[~ok_p] = -np.inf
            la = beta * (ll2 - ll) + (lp2 - lpri); u = np.log(rng.random(M)); a = (u < la) & np.isfinite(ll2)
            th[a], ll[a], lpri[a] = prop[a], ll2[a], lp2[a]; moved |= a; acc += a.mean(); sw += 1
            step_scale *= float(np.exp(np.clip(a.mean() - 0.25, -0.5, 0.5)))
            if sw % 8 == 0: cov = np.cov(th.T) + floor
        n_sweeps += sw; acc_all.append(acc / sw); steps += 1
        if verbose: print(f"  step {steps}: beta {beta:.3g}  unique {len(np.unique(th[:, 0]))}  sweeps {sw}  acc {acc / sw:.2f}  step_scale {step_scale:.3g}  sd(E_c1) {th[:, 0].std():.3g}", flush=True)
        if steps > 300: break
    return th, {"steps": steps, "sweeps": n_sweeps, "accept_mean": float(np.mean(acc_all)), "accept_last": float(acc_all[-1]), "final_beta": float(beta), "unique_E_c1": int(len(np.unique(th[:, 0])))}


def check_feasibility(n=300, scale=2.0, seed=0):
    """How often does 'my' feasibility rule disagree with QArrayEnv construction on prior draws?"""
    from qarray_env import QArrayEnv, InfeasibleDeviceParamsError
    from kalman import vector_to_params
    rng = np.random.default_rng(seed); mean, sd, strata = prior_spec(scale)
    th = np.empty((n, 5)); th[:, :4] = mean + sd * rng.standard_normal((n, 4))
    k = rng.choice(3, size=n, p=[s[2] / sum(x[2] for x in strata) for s in strata])
    th[:, 4] = np.array([s[0] for s in strata])[k] + np.array([s[1] for s in strata])[k] * rng.standard_normal(n)
    _, _, ok = geometry(th); dis = 0
    for t, o in zip(th, ok):
        try:
            QArrayEnv(vector_to_params(np.asarray(t, float), E_cm_intra1=0.3, E_cm_intra2=0.3)); q = True
        except InfeasibleDeviceParamsError: q = False
        except Exception: q = False
        dis += (q != o)
    return {"n": n, "mine_ok": int(ok.sum()), "disagree": int(dis)}
