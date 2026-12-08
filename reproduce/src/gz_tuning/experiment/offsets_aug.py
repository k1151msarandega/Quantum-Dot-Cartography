# src/gz_tuning/experiment/offsets_aug.py
"""EXPLORATORY remedy for unknown gate offsets, second design: the offsets are part of each particle's GAUSSIAN state.
State per particle: (theta, b) in R^9 with b_g = alpha_g * o_g, so the potential is  Cgd v + b  (bilinear alpha*o coupling removed);  the prior is o ~ N(0, s0^2 I),
i.e. b_g ~ N(0, (alpha_g s0)^2), split over the particles exactly like theta (mean shrunk by sqrt(1-lambda), covariance lambda * prior variance).
  * the frozen code sees the 5-D theta marginal (properties mu, Sigma); the full 9-D state is visible only inside the filter update, which is run with the full state exposed;
  * 9-D unscented statistical linearisation: generated from the SOURCE of the frozen sigma_points.unscented_moments (geometry from the theta part of each point, potential Cgd v + b_point);
  * 9-D EKF-style update with the unscented gain, 9-D Jacobian (jax, exact) for the fall-back path;
  * resample copies the 9-D state; rejuvenation = exact-likelihood Metropolis sweeps over (theta, b) with prior N(0,s0^2) on o (Jacobian 1/prod alpha_g), covariance rebuilt as lambda * cloud covariance;
  * acquisition and plug-in decision evaluate each particle at its mean offset o = b/alpha (the existing helpers); acquisition information is the theta-marginal (stated limitation).
With prior sd 0 nothing is installed beyond inert properties (checked bit for bit against a stored seed)."""
import copy, inspect, re
import numpy as np
import jax, jax.numpy as jnp
import ref_sampler as RS
import sigma_points as SPm
import particle_filter as PFm
import kalman as KM
import candidate_search as CS
import batched_fim as BF
import task_success as ts
import rejuvenation as RJ
import offsets_remedy as OR
from qarray_env import QArrayEnv
from qarray_jax import _maxwell_form, solve_c_self_jax
from local_candidates import local_candidate_states

LAMBDA = 0.25
OFF = OR.OFF
K = KM.ParticleKalmanFilter

# ---------------------------------------------------------------- state exposure: theta marginal by default, full 9-D state while _full
K._mu9 = None; K._S9 = None; K._full = False
def _get_mu(self):
    if self._mu9 is None: return self.__dict__["_mu"]
    return self._mu9 if self._full else self._mu9[:5]
def _set_mu(self, v):
    v = np.asarray(v, float)
    if self._mu9 is None: self.__dict__["_mu"] = v
    elif self._full: self._mu9 = v.copy()
    else: self._mu9 = np.concatenate([v, self._mu9[5:]])
def _get_S(self):
    if self._S9 is None: return self.__dict__["_S"]
    return self._S9 if self._full else self._S9[:5, :5]
def _set_S(self, v):
    v = np.asarray(v, float)
    if self._S9 is None: self.__dict__["_S"] = v
    elif self._full: self._S9 = v.copy()
    else: self._S9 = self._S9.copy(); self._S9[:5, :5] = v
def _get_o(self):
    if self._mu9 is None: return np.zeros(4)
    return self._mu9[5:] / self._mu9[[2, 2, 3, 3]]
K.mu = property(_get_mu, _set_mu); K.Sigma = property(_get_S, _set_S); K.o = property(_get_o)

# ---------------------------------------------------------------- 9-D observation function and Jacobian
_KB = 8.617333262145e-5
def _pred9(u9, vg, cand, lx, m1, m2, kT):
    E1, E2, a1, a2, cx = u9[0], u9[1], u9[2], u9[3], u9[4]
    cs = solve_c_self_jax(jnp.array([E1, E1, E2, E2]), cx, a1, a2, m1, m2, lx); cinv, cgd = _maxwell_form(cs, cx, a1, a2, m1, m2)
    d = cand - (cgd @ vg + u9[5:]); F = jnp.einsum("ki,ij,kj->k", d, cinv, d); P = jax.nn.softmax(-F / kT); return P @ cand
_H9 = jax.jit(jax.jacrev(_pred9, argnums=0), static_argnums=(4, 5, 6)); _P9 = jax.jit(_pred9, static_argnums=(4, 5, 6))
def jacobian9(self, vg, *, T, env):
    """(4,9) exact derivative of the soft prediction w.r.t. (theta, b) at this particle's mean; candidates from the (shifted) environment's own prediction."""
    pred = env.soft_prediction(np.asarray(vg, float), T=T); cand = local_candidate_states(pred[None, :], epsilon=0.02)
    if cand.shape[0] == 1: return np.zeros((4, 9))
    lx = jnp.asarray(np.log(np.diag(env._Cdd))); args = (jnp.asarray(self._mu9), jnp.asarray(np.asarray(vg, float)), jnp.asarray(cand), lx, float(self.E_cm_intra1), float(self.E_cm_intra2), float(_KB * T))
    return np.asarray(_H9(*args))

# ---------------------------------------------------------------- 9-D unscented moments, generated from the frozen function's source
_src = inspect.getsource(SPm.unscented_moments)
for old, new in [("_geom_batch(float(m1), float(m2))(jnp.asarray(flat), jnp.asarray(lx))", "_geom_batch(float(m1), float(m2))(jnp.asarray(flat[:, :5]), jnp.asarray(lx))"),
                 ("_geom_batch_lm(float(m1), float(m2))(jnp.asarray(pts[j]), jnp.asarray(np.repeat(log_x0s[j][None], P, axis=0)))", "_geom_batch_lm(float(m1), float(m2))(jnp.asarray(pts[j][:, :5]), jnp.asarray(np.repeat(log_x0s[j][None], P, axis=0)))"),
                 ("_geom_batch_lm(float(m1), float(m2))(jnp.asarray(pts[i]), jnp.asarray(np.repeat(log_x0s[i][None], P, axis=0)))", "_geom_batch_lm(float(m1), float(m2))(jnp.asarray(pts[i][:, :5]), jnp.asarray(np.repeat(log_x0s[i][None], P, axis=0)))"),
                 ("a = cgd * np.asarray(vg, float)[None, None, :]", "a = cgd * np.asarray(vg, float)[None, None, :] + pts[:, :, 5:9]")]:
    assert _src.count(old) == 1, old; _src = _src.replace(old, new)
_ns = {k: getattr(SPm, k) for k in dir(SPm) if not k.startswith("__")}; exec(compile(_src, "unscented_moments_9d", "exec"), _ns); _um9 = _ns["unscented_moments"]
_um5 = SPm.unscented_moments
def unscented_dispatch(mus, Sigmas, base_states, log_x0s, vg, **kw):
    return (_um9 if np.asarray(mus).shape[1] == 9 else _um5)(mus, Sigmas, base_states, log_x0s, vg, **kw)

# ---------------------------------------------------------------- 9-D filter update (plain EKF form with the supplied H; same back-off rule as the frozen update)
_kj, _ku = K.jacobian, K.update
def jac(self, vg, *, T, env=None):
    if self._mu9 is None: return _kj(self, vg, T=T, env=env)
    if self._full: return jacobian9(self, vg, T=T, env=env)
    env = getattr(env, "base", env); return _kj(self, np.asarray(vg, float) + self.o, T=T, env=env)
def upd(self, measured, vg, R, *, T=0.05, env=None, H=None, damped=False, gate=None, predicted=None):
    if self._mu9 is None or not self._full: return _ku(self, measured, vg, R, T=T, env=env, H=H, damped=damped, gate=gate, predicted=predicted)
    measured = np.asarray(measured, float); vg = np.asarray(vg, float); env = env if env is not None else ShiftedEnv(QArrayEnv(self.params), self.o)
    if H is None: H = jacobian9(self, vg, T=T, env=env)
    if predicted is None: predicted = env.soft_prediction(vg, T=T)
    innov = measured - predicted; mu, S = self._mu9, self._S9; Sg = H @ S @ H.T + R; Kg = S @ H.T @ np.linalg.inv(Sg); nb = 0; sc = 1.0
    while True:
        cand = mu + sc * (Kg @ innov); bad = not np.all(np.isfinite(cand))
        if not bad:
            try: QArrayEnv(KM.vector_to_params(cand[:5], E_cm_intra1=self.E_cm_intra1, E_cm_intra2=self.E_cm_intra2))
            except KM.InfeasibleDeviceParamsError: bad = True
        if not bad: break
        nb += 1
        if nb > self.max_backoffs: return KM.KalmanUpdateResult(False, nb, innov)
        sc *= 0.5
    self._mu9 = cand; IKH = np.eye(9) - Kg @ H; Sc = IKH @ S @ IKH.T + Kg @ R @ Kg.T
    if np.all(np.isfinite(Sc)): self._S9 = Sc
    return KM.KalmanUpdateResult(True, nb, sc * innov)

class ShiftedEnv(OR.ShiftedEnv): pass

# ---------------------------------------------------------------- rejuvenation over (theta, b)
def rejuvenate_aug(pf, vgs, ys, rng, scale_prior=2.0, sweeps=24, kalman_off=False, T=100.0, E_cm=0.3, sigma=0.05):
    s0 = OFF["sd"]
    if s0 <= 0: return RJ_orig(pf, vgs, ys, rng, scale_prior, sweeps, kalman_off, T, E_cm, sigma)
    w = np.array([p.weight for p in pf.particles], float); w /= w.sum(); M = len(w); idx = rng.choice(M, M, p=w)
    mu0 = np.stack([pf.particles[i].kalman._mu9.copy() for i in idx]); Z = np.empty((M, 9))
    for k, i in enumerate(idx):
        try: Z[k] = rng.multivariate_normal(pf.particles[i].kalman._mu9, pf.particles[i].kalman._S9)
        except Exception: Z[k] = pf.particles[i].kalman._mu9
    alp = lambda th: th[:, [2, 2, 3, 3]]
    def lprior(Zm):
        th, b = Zm[:, :5], Zm[:, 5:]; ok = (th[:, 4] > 0) & (th[:, :4] > 0).all(axis=1); out = np.full(len(Zm), -np.inf)
        if ok.any():
            a = alp(th[ok]); out[ok] = RS.prior_logpdf(th[ok], scale_prior) - 0.5 * ((b[ok] / a / s0) ** 2).sum(axis=1) - np.log(a).sum(axis=1)
        return out
    good = np.isfinite(lprior(Z)); Z = np.where(good[:, None], Z, mu0)
    def loglik(Zm, mask):
        out = np.full(len(Zm), -np.inf)
        if mask.any(): th = Zm[mask, :5]; out[mask] = OR._ll(th, Zm[mask, 5:] / alp(th), vgs, ys, T, sigma, E_cm, E_cm)
        return out
    lp = lprior(Z); ll = loglik(Z, np.isfinite(lp)); acc_tot = 0.0; scale = 0.5
    _, sdp, _ = RS.prior_spec(scale_prior); a_bar = Z[:, [2, 3]].mean(axis=0); glob = np.array([*sdp, 0.04 * scale_prior, *(s0 * a_bar[[0, 0, 1, 1]])])
    for sw in range(sweeps):
        if sw % 2 == 0: L = np.linalg.cholesky((2.38 ** 2 / 9) * scale * (np.cov(Z.T) + np.diag((1e-6 * glob) ** 2))); step = rng.standard_normal((M, 9)) @ L.T
        else: step = 0.15 * glob * rng.standard_normal((M, 9))
        P = Z + step; lp2 = lprior(P); ll2 = loglik(P, np.isfinite(lp2))
        a = (np.log(rng.random(M)) < (ll2 - ll) + (lp2 - lp)) & np.isfinite(ll2); Z[a], ll[a], lp[a] = P[a], ll2[a], lp2[a]; acc_tot += a.mean()
        if sw % 2 == 0: scale *= float(np.exp(np.clip(a.mean() - 0.25, -0.5, 0.5)))
    cov = LAMBDA * (np.cov(Z.T) + np.diag((1e-6 * glob) ** 2)); nrev = 0
    for k, p in enumerate(pf.particles):
        p.kalman._mu9 = Z[k].copy(); p.kalman._S9 = cov.copy(); p.weight = 1.0 / M
        try: QArrayEnv(KM.vector_to_params(Z[k, :5], E_cm_intra1=p.kalman.E_cm_intra1, E_cm_intra2=p.kalman.E_cm_intra2))
        except Exception: p.kalman._mu9 = mu0[k].copy(); nrev += 1
    return acc_tot / sweeps, nrev
RJ_orig = RJ.rejuvenate

def assign_offsets(pf, rng):
    """Extend every particle to the 9-D state; b drawn like theta (shrunk mean, covariance LAMBDA * prior variance)."""
    s0 = OFF["sd"]
    if s0 > 0:
        for p in pf.particles:
            k = p.kalman; a = k.mu[[2, 2, 3, 3]]; b = np.sqrt(1.0 - LAMBDA) * a * s0 * rng.standard_normal(4)
            S = np.zeros((9, 9)); S[:5, :5] = k.Sigma; S[5:, 5:] = np.diag(LAMBDA * (a * s0) ** 2); k._mu9 = np.concatenate([k.mu, b]); k._S9 = S
    return pf

def install(prior_sd):
    OFF["sd"] = float(prior_sd)
    K.jacobian, K.update = jac, upd; SPm.unscented_moments = unscented_dispatch
    BF.batched_observation_jacobians = OR._batched_jac_off; ts.PlugInDecision = OR.PlugInOff; RJ.rejuvenate = rejuvenate_aug
    pu, pr = PFm.RBParticleFilter.update, PFm.RBParticleFilter.resample
    def update(self, *a, **k):
        if OFF["sd"] <= 0: return pu(self, *a, **k)
        for p in self.particles: p.kalman._full = True
        try:
            envs = k.get("envs"); k["envs"] = [e if isinstance(e, ShiftedEnv) else ShiftedEnv(e, p.kalman.o) for e, p in zip(envs, self.particles)] if envs is not None else [ShiftedEnv(QArrayEnv(p.kalman.params), p.kalman.o) for p in self.particles]
            return pu(self, *a, **k)
        finally:
            for p in self.particles: p.kalman._full = False
    def resample(self, rng, **k):
        if OFF["sd"] <= 0: return pr(self, rng, **k)
        n = self.n_particles; w = np.array([p.weight for p in self.particles]); r2 = copy.deepcopy(rng); pos = (np.arange(n) + r2.uniform()) / n; cs = np.cumsum(w); cs[-1] = 1.0
        src = np.searchsorted(cs, pos); saved = [(p.kalman._mu9.copy(), p.kalman._S9.copy()) for p in self.particles]; pr(self, rng, **k)
        for p, i in zip(self.particles, src):
            mu9, S9 = saved[i]; new = mu9.copy(); new[:5] = p.kalman.mu; p.kalman._mu9 = new; p.kalman._S9 = S9.copy()
    PFm.RBParticleFilter.update, PFm.RBParticleFilter.resample = update, resample
    def build_particle_envs(pf):
        OR.OFF["cur"] = np.stack([p.kalman.o for p in pf.particles]); envs = [ShiftedEnv(QArrayEnv(p.kalman.params), p.kalman.o) for p in pf.particles]; return envs, [np.diag(e._Cdd).copy() for e in envs]
    CS.build_particle_envs = build_particle_envs
