# src/gz_tuning/experiment/offsets_remedy.py
"""EXPLORATORY remedy for unknown gate-voltage offsets: every particle carries its own offset label o (4 gate voltages, prior N(0, s^2 I)) in addition to theta; the device is observed at v + o.
Nothing in the frozen method files is changed; claim1_offsets_remedy.py installs these pieces around the unchanged claim1_rmse.py:
  * the Kalman/particle-filter update evaluates every particle at v + o_i (environments, Jacobians, unscented moments, innovation), the label itself is NOT updated by the Kalman step;
  * acquisition (BALD and FIM) evaluates each particle at candidate + o_i;  the plug-in decision applies a recommendation v to particle i as v + o_i;
  * rejuvenation = exact-likelihood random-walk Metropolis sweeps on (theta, o) jointly (9-D; cloud-scale and inflated global proposals), prior N(0,s^2) on o, rebuilt theta covariance = 0.25*sample covariance of theta;
  * labels are carried through resampling; with prior sd 0 everything reduces to the unmodified filter (checked bit-for-bit on a stored seed).
"""
import copy
import numpy as np
import ref_sampler as RS
import sigma_points as SPm
import particle_filter as PFm
import kalman as KM
import candidate_search as CS
import batched_fim as BF
import task_success as ts
import rejuvenation as RJ
from qarray_env import QArrayEnv

LAMBDA = 0.25
OFF = {"vec": None, "cur": None, "sd": 0.0}
KM.ParticleKalmanFilter.o = np.zeros(4); KM.ParticleKalmanFilter._inside = False

def _o(p): return getattr(p.kalman, "o", np.zeros(4))

class ShiftedEnv:
    def __init__(self, base, o): self.base, self.o = base, np.asarray(o, float)
    def __getattr__(self, k): return getattr(self.base, k)
    def soft_prediction(self, vg, **kw): return self.base.soft_prediction(np.asarray(vg, float) + self.o, **kw)
    def free_energy_at_candidates(self, c, vg): return self.base.free_energy_at_candidates(c, np.asarray(vg, float) + self.o)

def _per_particle_unscented(orig):
    def f(mus, Sigmas, base_states, log_x0s, vg, *, kT, m1, m2, kappa=1.0):
        ov = OFF["vec"]
        if ov is None or len(ov) != len(mus) or not np.any(ov): return orig(mus, Sigmas, base_states, log_x0s, vg, kT=kT, m1=m1, m2=m2, kappa=kappa)
        rs = [orig(mus[i:i + 1], Sigmas[i:i + 1], base_states[i:i + 1], log_x0s[i:i + 1], np.asarray(vg, float) + ov[i], kT=kT, m1=m1, m2=m2, kappa=kappa) for i in range(len(mus))]
        out = {k: np.concatenate([r[k] for r in rs], axis=0) for k in ("ybar", "Pyy", "Pxy", "Hbar", "EBern", "ok")}
        out["why"] = {k: np.concatenate([r["why"][k] for r in rs]) for k in rs[0]["why"]}; out["n_shrunk"] = sum(r["n_shrunk"] for r in rs); return out
    return f

def _batched_jac_off(params_list, candidates, *, T, log_x0s=None):
    """batched_fim.batched_observation_jacobians with particle n evaluated at candidates + o_n."""
    from qarray_jax import _log_c_self_x0
    o = OFF["cur"]; cands0 = np.asarray(candidates, dtype=np.float64); kBT = float(BF._KB_EV_PER_K * T); out = []
    for n, p in enumerate(params_list):
        cands = BF.jnp.asarray(cands0 + (o[n] if o is not None else 0.0)); theta = BF.jnp.array([p.E_c1, p.E_c2, p.alpha1, p.alpha2, p.cross_capacitance], dtype=BF.jnp.float64)
        lx = _log_c_self_x0(np.array([p.E_c1, p.E_c1, p.E_c2, p.E_c2]), p.alpha1, p.alpha2, p.E_cm_intra1, p.E_cm_intra2) if log_x0s is None else BF.jnp.asarray(log_x0s[n], dtype=BF.jnp.float64)
        (cinv, cgd), (dcinv, dcgd) = BF._geom_fn(float(p.E_cm_intra1), float(p.E_cm_intra2))(theta, lx)
        d_cinv, d_cgd = BF._cand_fn(kBT)(cinv, cgd, cands); H = BF.jnp.einsum("kiab,abj->kij", d_cinv, dcinv) + BF.jnp.einsum("kia,aj->kij", d_cgd, dcgd); out.append(np.asarray(H))
    return np.stack(out)

class PlugInOff(ts.PlugInDecision):
    def __init__(self, pf, **k): super().__init__(pf, **k); self.O = np.stack([_o(p) for p in pf.particles]); self.any = bool(np.any(self.O))
    def p_target(self, vg):
        if not self.any: return super().p_target(vg)
        a = np.einsum("nij,nj->ni", self.CGD, np.asarray(vg, float)[None, :] + self.O); cand = np.maximum(np.floor(a)[:, None, :] + self._bits[None], 0.0); is_t = np.all(cand == self.target, axis=2)
        allc = np.concatenate([cand, np.broadcast_to(self.target, (len(a), 1, len(self.target)))], axis=1); diff = allc - a[:, None, :]; F = np.einsum("nki,nij,nkj->nk", diff, self.CINV, diff); F[:, :-1][is_t] = np.inf
        e = np.exp(-(F - F.min(axis=1, keepdims=True)) / self.kT); return e[:, -1] / e.sum(axis=1)
    def choose(self, rng, n_local=60):
        if not self.any: return super().choose(rng, n_local)
        starts = []
        for g, o in zip(self.geo, self.O):
            s = g.region_centre_vg(self.target)
            if s is not None and np.all(np.isfinite(s)): starts.append(s - o)
        if not starts: starts = [np.full(len(self.target), 0.5 * self.vg_max)]
        S = np.clip(np.array(starts), 0.0, self.vg_max); cands = np.vstack([S, S.mean(axis=0)[None]]); vals = np.array([self.objective(c) for c in cands]); best, bestv = cands[int(np.argmax(vals))].copy(), float(vals.max()); rad = 0.05 * self.vg_max
        for _ in range(n_local):
            trial = np.clip(best + rad * rng.standard_normal(best.shape), 0.0, self.vg_max); tv = self.objective(trial)
            if tv > bestv: best, bestv = trial, tv
            else: rad *= 0.93
        return best, bestv

def install(prior_sd):
    OFF["sd"] = float(prior_sd)
    SPm.unscented_moments = _per_particle_unscented(SPm.unscented_moments)
    BF.batched_observation_jacobians = _batched_jac_off
    ts.PlugInDecision = PlugInOff; RJ.rejuvenate = rejuvenate_off
    kj, ku = KM.ParticleKalmanFilter.jacobian, KM.ParticleKalmanFilter.update
    def jac(self, vg, *, T, env=None):
        env = getattr(env, "base", env); return kj(self, vg if self._inside else np.asarray(vg, float) + self.o, T=T, env=env)
    def upd(self, measured, vg, R, *, env=None, **k):
        self._inside = True
        try: return ku(self, measured, np.asarray(vg, float) + self.o, R, env=getattr(env, "base", env), **k)
        finally: self._inside = False
    KM.ParticleKalmanFilter.jacobian, KM.ParticleKalmanFilter.update = jac, upd
    pu, pr = PFm.RBParticleFilter.update, PFm.RBParticleFilter.resample
    def update(self, *a, **k):
        OFF["vec"] = np.stack([_o(p) for p in self.particles]); envs = k.get("envs")
        k["envs"] = [e if isinstance(e, ShiftedEnv) else ShiftedEnv(e, _o(p)) for e, p in zip(envs, self.particles)] if envs is not None else [ShiftedEnv(QArrayEnv(p.kalman.params), _o(p)) for p in self.particles]
        return pu(self, *a, **k)
    def resample(self, rng, **k):
        n = self.n_particles; w = np.array([p.weight for p in self.particles]); r2 = copy.deepcopy(rng); pos = (np.arange(n) + r2.uniform()) / n; cs = np.cumsum(w); cs[-1] = 1.0
        labs = [_o(self.particles[i]).copy() for i in np.searchsorted(cs, pos)]; pr(self, rng, **k)
        for p, l in zip(self.particles, labs): p.kalman.o = l
    PFm.RBParticleFilter.update, PFm.RBParticleFilter.resample = update, resample
    def build_particle_envs(pf):
        OFF["cur"] = np.stack([_o(p) for p in pf.particles]); envs = [ShiftedEnv(QArrayEnv(p.kalman.params), _o(p)) for p in pf.particles]; return envs, [np.diag(e._Cdd).copy() for e in envs]
    CS.build_particle_envs = build_particle_envs

def assign_offsets(pf, rng):
    if OFF["sd"] > 0:
        for p in pf.particles: p.kalman.o = OFF["sd"] * rng.standard_normal(4)
    return pf

_ll_cache = {}
def _ll_fn_off(kT, sigma, eps=0.02):
    if (kT, sigma) not in _ll_cache:
        jax, jnp, BITS, _occ = RS.jax, RS.jnp, RS.BITS, RS._occ; s2 = sigma ** 2
        def one_reading(cinv, cgd, vg, y):
            pred = _occ(cinv, cgd, vg, kT); fl = jnp.floor(pred); frac = pred - fl; unc = (frac > eps) & (frac < 1 - eps)
            cand = jnp.where(unc[None, :], fl[None, :] + BITS, jnp.round(pred)[None, :]); keep = jnp.all(unc[None, :] | (BITS == 0), axis=1)
            a = cgd * vg; d = cand - a[None, :]; F = jnp.einsum("ki,ij,kj->k", d, cinv, d); lp = jnp.where(keep, -F / kT, -jnp.inf); lp = lp - jax.scipy.special.logsumexp(lp)
            ll = lp - 0.5 * jnp.sum((y[None, :] - cand) ** 2, axis=1) / s2; return jax.scipy.special.logsumexp(jnp.where(keep, ll, -jnp.inf))
        def one_theta(cinv, cgd, vgs, ys): return jnp.sum(jax.vmap(lambda v, y: one_reading(cinv, cgd, v, y))(vgs, ys))
        _ll_cache[(kT, sigma)] = jax.jit(jax.vmap(one_theta, in_axes=(0, 0, 0, None)))
    return _ll_cache[(kT, sigma)]

def _ll(th, o, vgs, ys, T, sigma, m1=0.3, m2=0.3):
    th = np.asarray(th, float); M = len(th); cinv, cgd, ok = RS.geometry(th, m1, m2); pad = (-M) % 64
    ci = np.concatenate([cinv, np.repeat(cinv[:1], pad, axis=0)]); cg = np.concatenate([cgd, np.repeat(cgd[:1], pad, axis=0)])
    V = np.asarray(vgs, float)[None] + o[:, None, :]; V = np.concatenate([V, np.repeat(V[:1], pad, axis=0)])
    ll = np.asarray(_ll_fn_off(float(RS.KB * T), float(sigma))(RS.jnp.asarray(ci), RS.jnp.asarray(cg), RS.jnp.asarray(V), RS.jnp.asarray(ys, float)))[:M]
    return np.where(ok & np.isfinite(ll), ll, -np.inf)

_orig_rejuvenate = RJ.rejuvenate
def rejuvenate_off(pf, vgs, ys, rng, scale_prior=2.0, sweeps=24, kalman_off=False, T=100.0, E_cm=0.3, sigma=0.05):
    s0 = OFF["sd"]
    if s0 <= 0: return _orig_rejuvenate(pf, vgs, ys, rng, scale_prior, sweeps, kalman_off, T, E_cm, sigma)
    w = np.array([p.weight for p in pf.particles], float); w /= w.sum(); M = len(w); idx = rng.choice(M, M, p=w); th = np.empty((M, 5)); mu0 = np.stack([pf.particles[i].kalman.mu.copy() for i in idx]); o = np.stack([_o(pf.particles[i]).copy() for i in idx]); o0 = o.copy()
    for k, i in enumerate(idx):
        mu, S = pf.particles[i].kalman.mu, pf.particles[i].kalman.Sigma
        try: th[k] = rng.multivariate_normal(mu, S)
        except Exception: th[k] = mu
    good = np.isfinite(RS.prior_logpdf(th, scale_prior)) & (th[:, 4] > 0) & (th[:, :4] > 0).all(axis=1); th = np.where(good[:, None], th, mu0)
    lo = lambda o_: -0.5 * ((o_ / s0) ** 2).sum(axis=1)
    ll = _ll(th, o, vgs, ys, T, sigma, E_cm, E_cm); lpri = RS.prior_logpdf(th, scale_prior) + lo(o); acc_tot = 0.0; scale = 0.5
    _, sdp, _ = RS.prior_spec(scale_prior); glob_sd = np.array([*sdp, 0.04 * scale_prior, *([s0] * 4)])
    for sw in range(sweeps):
        Z = np.hstack([th, o])
        if sw % 2 == 0:
            L = np.linalg.cholesky((2.38 ** 2 / 9) * scale * (np.cov(Z.T) + np.diag((1e-6 * glob_sd) ** 2))); step = rng.standard_normal((M, 9)) @ L.T
        else: step = 0.15 * glob_sd * rng.standard_normal((M, 9))
        prop = Z + step; pt, po = prop[:, :5], prop[:, 5:]; lp2 = RS.prior_logpdf(pt, scale_prior); ok = np.isfinite(lp2) & (pt[:, 4] > 0) & (pt[:, :4] > 0).all(axis=1); lp2 = lp2 + lo(po)
        ll2 = _ll(pt, po, vgs, ys, T, sigma, E_cm, E_cm); ll2[~ok] = -np.inf
        a = (np.log(rng.random(M)) < (ll2 - ll) + (lp2 - lpri)) & np.isfinite(ll2); th[a], o[a], ll[a], lpri[a] = pt[a], po[a], ll2[a], lp2[a]; acc_tot += a.mean()
        if sw % 2 == 0: scale *= float(np.exp(np.clip(a.mean() - 0.25, -0.5, 0.5)))
    cov = LAMBDA * (np.cov(th.T) + np.diag((1e-6 * glob_sd[:5]) ** 2)); nrev = 0
    if kalman_off: cov = np.diag((1e-4 * glob_sd[:5]) ** 2)
    for k, p in enumerate(pf.particles):
        p.kalman.mu = th[k].copy(); p.kalman.Sigma = cov.copy(); p.weight = 1.0 / M; p.kalman.o = o[k].copy()
        try: QArrayEnv(p.kalman.params)
        except Exception: p.kalman.mu = mu0[k].copy(); p.kalman.o = o0[k].copy(); nrev += 1
    return acc_tot / sweeps, nrev
