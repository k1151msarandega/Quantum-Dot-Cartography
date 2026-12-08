# src/gz_tuning/experiment/ecm_marginal.py
"""EXPLORATORY remedy for the E_cm scale degeneracy: the filter carries an uncertain mutual capacitance E_cm as a discrete per-particle label drawn from a grid (uniform prior), instead of assuming it known.
Nothing in the frozen method files is changed; claim1_ecm.py installs these pieces around the unchanged claim1_rmse.py:
  * every particle's Kalman object carries its own E_cm (the fields already exist); the batched geometry/FIM code already reads them per particle;
  * the unscented moments in ParticleFilter.update (which take ONE scalar E_cm) are evaluated per E_cm group and reassembled;
  * rejuvenation: exact-likelihood random-walk sweeps at fixed E_cm per particle (likelihood evaluated per group) PLUS a reversible ridge move between neighbouring grid values
    (E_cm -> E_cm*r, E_c -> E_c/r, C_cross -> C_cross*r, alpha unchanged; Jacobian r^-1; uniform prior on the grid), and the rebuilt per-particle covariance is the pooled WITHIN-group covariance;
  * with a one-value grid everything reduces to the unmodified filter (checked bit-for-bit on stored seeds).
"""
import numpy as np
import ref_sampler as RS
import sigma_points as SPm
import particle_filter as PFm
from qarray_env import QArrayEnv

LAMBDA = 0.25
ECM = {"vec": None, "grid": [0.3]}

def _grouped_unscented(orig):
    def f(mus, Sigmas, base_states, log_x0s, vg, *, kT, m1, m2, kappa=1.0):
        ev = ECM["vec"]
        if ev is None or len(ev) != len(mus) or np.all(ev == ev[0]): return orig(mus, Sigmas, base_states, log_x0s, vg, kT=kT, m1=float(ev[0]) if ev is not None and len(ev) == len(mus) else m1, m2=float(ev[0]) if ev is not None and len(ev) == len(mus) else m2, kappa=kappa)
        out = {}
        for e in np.unique(ev):
            idx = np.where(ev == e)[0]; r = orig(mus[idx], Sigmas[idx], base_states[idx], log_x0s[idx], vg, kT=kT, m1=float(e), m2=float(e), kappa=kappa)
            for k, v in r.items():
                if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(idx):
                    if k not in out: out[k] = np.empty((len(mus),) + v.shape[1:], v.dtype)
                    out[k][idx] = v
                else: out[k] = out.get(k, 0) + v if np.isscalar(v) else v
        return out
    return f

def install(grid):
    ECM["grid"] = [float(g) for g in grid]
    SPm.unscented_moments = _grouped_unscented(SPm.unscented_moments)
    upd = PFm.RBParticleFilter.update
    def update(self, *a, **k):
        ECM["vec"] = np.array([p.kalman.E_cm_intra1 for p in self.particles], float); return upd(self, *a, **k)
    PFm.RBParticleFilter.update = update

def assign_grid(pf):
    """Spread the particles over the grid (cycling); a particle whose theta the simulator cannot build at its E_cm tries the other grid values nearest to 0.3 first."""
    G = ECM["grid"]; order = sorted(range(len(G)), key=lambda j: abs(G[j] - 0.3)); n = 0
    for k, p in enumerate(pf.particles):
        for j in [k % len(G)] + order:
            p.kalman.E_cm_intra1 = p.kalman.E_cm_intra2 = G[j]
            try: QArrayEnv(p.kalman.params); break
            except Exception: continue
        else: raise RuntimeError("particle unbuildable at every grid E_cm")
    return pf

def _ll(th, e, vgs, ys, T, sigma):
    out = np.empty(len(th))
    for v in np.unique(e):
        i = np.where(e == v)[0]; out[i] = RS.loglik(th[i], vgs, ys, T=T, sigma=sigma, m1=float(v), m2=float(v))
    return out

def rejuvenate_ecm(pf, vgs, ys, rng, scale_prior=2.0, sweeps=24, kalman_off=False, T=100.0, E_cm=0.3, sigma=0.05):
    G = np.array(ECM["grid"]); multi = len(G) > 1
    w = np.array([p.weight for p in pf.particles], float); w /= w.sum(); M = len(w)
    idx = rng.choice(M, M, p=w); th = np.empty((M, 5)); mu0 = np.stack([pf.particles[i].kalman.mu.copy() for i in idx]); e = np.array([pf.particles[i].kalman.E_cm_intra1 for i in idx], float); e0 = e.copy()
    for k, i in enumerate(idx):
        mu, S = pf.particles[i].kalman.mu, pf.particles[i].kalman.Sigma
        try: th[k] = rng.multivariate_normal(mu, S)
        except Exception: th[k] = mu
    good = np.isfinite(RS.prior_logpdf(th, scale_prior)) & (th[:, 4] > 0) & (th[:, :4] > 0).all(axis=1)
    th = np.where(good[:, None], th, mu0)
    ll = _ll(th, e, vgs, ys, T, sigma); lpri = RS.prior_logpdf(th, scale_prior); acc_tot = 0.0; scale = 0.5; acc_e = []
    _, sdp, _ = RS.prior_spec(scale_prior); glob_sd = np.array([*sdp, 0.04 * scale_prior])
    def within_cov():
        if not multi: return np.cov(th.T)
        R = th.copy()
        for v in np.unique(e): R[e == v] -= th[e == v].mean(0)
        return R.T @ R / max(M - len(np.unique(e)), 1)
    for sw in range(sweeps):
        if sw % 2 == 0:
            L = np.linalg.cholesky((2.38 ** 2 / 5) * scale * (within_cov() + np.diag((1e-6 * glob_sd) ** 2))); step = rng.standard_normal((M, 5)) @ L.T
        else:
            step = 0.15 * glob_sd * rng.standard_normal((M, 5))
        prop = th + step; lp2 = RS.prior_logpdf(prop, scale_prior); ok = np.isfinite(lp2) & (prop[:, 4] > 0) & (prop[:, :4] > 0).all(axis=1)
        ll2 = _ll(prop, e, vgs, ys, T, sigma); ll2[~ok] = -np.inf
        a = (np.log(rng.random(M)) < (ll2 - ll) + (lp2 - lpri)) & np.isfinite(ll2); th[a], ll[a], lpri[a] = prop[a], ll2[a], lp2[a]; acc_tot += a.mean()
        if sw % 2 == 0: scale *= float(np.exp(np.clip(a.mean() - 0.25, -0.5, 0.5)))
        if multi:                                                                    # reversible ridge move between neighbouring grid values
            j = np.array([int(np.argmin(np.abs(G - v))) for v in e]); jn = j + rng.choice([-1, 1], size=M); inb = (jn >= 0) & (jn < len(G)); jn = np.clip(jn, 0, len(G) - 1)
            e2 = G[jn]; r = e2 / e; prop = th.copy(); prop[:, :2] = th[:, :2] / r[:, None]; prop[:, 4] = th[:, 4] * r
            lp2 = RS.prior_logpdf(prop, scale_prior); ok = inb & np.isfinite(lp2) & (prop[:, 4] > 0) & (prop[:, :4] > 0).all(axis=1)
            ll2 = _ll(prop, e2, vgs, ys, T, sigma); ll2[~ok] = -np.inf
            a = (np.log(rng.random(M)) < (ll2 - ll) + (lp2 - lpri) - np.log(r)) & np.isfinite(ll2); th[a], ll[a], lpri[a], e[a] = prop[a], ll2[a], lp2[a], e2[a]; acc_e.append(a.mean())
    cov = LAMBDA * (within_cov() + np.diag((1e-6 * glob_sd) ** 2)); nrev = 0
    if kalman_off: cov = np.diag((1e-4 * glob_sd) ** 2)
    for k, p in enumerate(pf.particles):
        p.kalman.mu = th[k].copy(); p.kalman.Sigma = cov.copy(); p.weight = 1.0 / M; p.kalman.E_cm_intra1 = p.kalman.E_cm_intra2 = float(e[k])
        try: QArrayEnv(p.kalman.params)
        except Exception: p.kalman.mu = mu0[k].copy(); p.kalman.E_cm_intra1 = p.kalman.E_cm_intra2 = float(e0[k]); nrev += 1
    return acc_tot / sweeps, nrev
