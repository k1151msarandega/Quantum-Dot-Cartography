# src/gz_tuning/experiment/offsets_fisher.py
"""Fisher spectrum with gate offsets, at the true device of one dev seed.
Coordinates: (log E_c1, log E_c2, log alpha1, log alpha2, log C_cross, b1..b4) with b_g = alpha_g * o_g (so the potential is cgd.v + b).
J is the expected categorical Fisher information of the occupation channel, summed over (a) a dense Sobol sample of voltages and (b) the readings
the run actually took.  Printed: eigenvalues of J scaled by the prior SDs (values << 1: prior-dominated), the weakest eigenvectors, and the Laplace
(J + prior precision)^-1 standard deviation of each offset o_g.   usage: python offsets_fisher.py <result.json> <mag> [log2 n sobol]"""
import json, sys, warnings
import numpy as np, jax, jax.numpy as jnp
warnings.filterwarnings("ignore")
from scipy.stats import qmc
from local_candidates import local_candidate_states
from qarray_env import DeviceParams, QArrayEnv
from qarray_jax import _maxwell_form, solve_c_self_jax
KB, T = 8.617333262145e-5, 100.0
f = sys.argv[1]; mag = float(sys.argv[2]); m = int(sys.argv[3]) if len(sys.argv) > 3 else 11
r = json.load(open(f)); seed = int(r["seed"]); th0 = np.array(r["truth"], float); o_true = mag * np.random.default_rng(555_000 + seed).choice([-1.0, 1.0], size=4)
P_ = DeviceParams(E_c1=th0[0], E_c2=th0[1], alpha1=th0[2], alpha2=th0[3], E_cm_intra1=0.3, E_cm_intra2=0.3, cross_capacitance=th0[4]); ENV = QArrayEnv(P_)
LX = jnp.array(np.log(np.diag(ENV._Cdd)))
def geom(u5):
    E1, E2, a1, a2, cx = jnp.exp(u5)
    cs = solve_c_self_jax(jnp.array([E1, E1, E2, E2]), cx, a1, a2, 0.3, 0.3, LX)
    return _maxwell_form(cs, cx, a1, a2, 0.3, 0.3)
def probs(u9, vg, cand):
    cinv, cgd = geom(u9[:5]); diff = cand - (cgd @ vg + u9[5:])
    return jax.nn.softmax(-jnp.einsum("ki,ij,kj->k", diff, cinv, diff) / (KB * T))
dprobs = jax.jit(jax.jacobian(probs, argnums=0)); pj = jax.jit(probs)
cinv0, cgd0 = geom(jnp.log(th0)); assert np.allclose(np.asarray(cgd0), np.diag(np.diag(np.asarray(cgd0))), atol=1e-9), "cgd not diagonal"
al_gate = np.diag(np.asarray(cgd0)); b_true = al_gate * o_true; U0 = jnp.array(np.concatenate([np.log(th0), b_true]))
def info(vg):
    pred = ENV.soft_prediction(np.asarray(vg) + o_true, T=T); cand = local_candidate_states(pred[None, :], epsilon=0.02)
    if cand.shape[0] == 1: return np.zeros((9, 9))
    P = np.asarray(pj(U0, jnp.array(vg), jnp.array(cand))); dP = np.asarray(dprobs(U0, jnp.array(vg), jnp.array(cand)))
    return (dP / np.maximum(P, 1e-300)[:, None]).T @ dP
# prior SDs in these coordinates (scale 2 prior: E 0.6, alpha 0.03, C_cross ~0.06; o sd 2 -> b sd alpha*2)
sdth = np.array([0.6, 0.6, 0.03, 0.03, 0.06]); sdu = np.concatenate([sdth / th0, 2.0 * al_gate]); S = np.diag(sdu)
names = ["E_c1", "E_c2", "a1", "a2", "Cx", "b1", "b2", "b3", "b4"]
def report(J, label):
    Js = S @ J @ S; ev, V = np.linalg.eigh(Js); print(f"\n[{label}] prior-SD-scaled eigenvalues (asc): " + " ".join(f"{e:.2e}" for e in ev))
    for j in range(3):
        v = V[:, j] * np.sign(V[np.argmax(np.abs(V[:, j])), j]); print(f"   eigvec {j} ({ev[j]:.2e}): " + " ".join(f"{n}:{c:+.2f}" for n, c in zip(names, v) if abs(c) > 0.15))
    Pi = np.linalg.inv(J + np.diag(1 / sdu ** 2)); sd = np.sqrt(np.diag(Pi)); print("   Laplace posterior SD of o_g = SD(b_g)/alpha_g :", " ".join(f"{sd[5 + g] / al_gate[g]:.3f}" for g in range(4)), "  (prior SD 2)")
    print("   Laplace posterior SD of log E_c1, log E_c2 :", f"{sd[0]:.3f} {sd[1]:.3f}", "  with no offsets (b fixed at truth):", " ".join(f"{np.sqrt(np.diag(np.linalg.inv(J[:5, :5] + np.diag(1 / sdu[:5] ** 2))))[i]:.3f}" for i in (0, 1)))
print(f"seed {seed}  truth {np.round(th0, 4).tolist()}  true offsets {o_true.tolist()}  b_true {np.round(b_true, 4).tolist()}")
pts = qmc.Sobol(4, scramble=True, seed=0).random_base2(m) * (1.0 / 0.06 * 1.5); Jg = sum(info(v) for v in pts); report(Jg, f"Sobol grid, {len(pts)} voltages")
arm = [k for k in r["arm_logs"]][0]; vgs = [np.array(v) for v, _ in r["arm_logs"][arm]]; Jr = sum(info(v) for v in vgs); report(Jr, f"the {len(vgs)} readings actually taken ({arm})")
