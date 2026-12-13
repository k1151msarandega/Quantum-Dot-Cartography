"""EXPLORATORY (not pre-registered). Offset-charge (q0) variant of cold_start_sweep.py (paper's prior, m=1).
Env var Q0_HALF = half-width h in electrons: per seed q0 ~ U(-h,h)^4 (rng 555000+seed) is added to the TRUE device's dot charges; the filter is unaware.
In the constant-interaction model this is exactly a gate shift o = q0/alpha per gate, so readings are taken at v+o and the recommendation is judged on the
true device at v*+o. Agent commands (v_t, v*) stay clipped to [0,25]; the effective voltage v+o is not clipped. Q0_HALF=0 reproduces the m=1 baseline.
usage:  Q0_HALF=0.5 python offset_charge_sweep.py 1 <seed_lo> <seed_hi> <out_dir> [steps=5]      (first argument m is kept at 1)"""
import json, os, sys
import numpy as np
import _setup
Q0 = float(os.environ.get("Q0_HALF", "0"))
import claim1_rmse as C
from particle_init import CouplingStratum, SharedPriorSpec
m, lo, hi, out = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 5
tm = float(sys.argv[6]) if len(sys.argv) > 6 else m   # width multiplier of the prior the TRUE device is drawn from
S = 2.0
def spec(m):
    sp = SharedPriorSpec(mean={"E_c1": 2.0, "E_c2": 2.0, "alpha1": 0.06, "alpha2": 0.06},
                         std={"E_c1": 0.3 * S, "E_c2": 0.3 * S, "alpha1": 0.015 * S * m, "alpha2": 0.015 * S * m})
    strata = [CouplingStratum(0.0, 0.01 * S * m, 0.34), CouplingStratum(0.05, 0.02 * S * m, 0.33), CouplingStratum(0.12, 0.03 * S * m, 0.33)]
    return sp, strata, np.array([0.09, 0.09, 0.000225, 0.000225, 0.0009]) * S ** 2
prior_spec = lambda: spec(m)
C.prior_spec = prior_spec
from particle_init import sample_prior_truth
def set_truth(seed):
    sp, strata, _ = spec(tm)
    mu, params = sample_prior_truth(sp, strata, E_cm_intra1=0.3, E_cm_intra2=0.3, rng=np.random.default_rng(10_000 + seed))
    C.GROUND_TRUTH, C.TRUE_VEC = params, np.asarray(mu, dtype=np.float64)
OFF = {"o": np.zeros(4)}
_set_truth0 = set_truth
def set_truth(seed):
    _set_truth0(seed)
    g = C.GROUND_TRUTH; q0 = Q0 * np.random.default_rng(555_000 + int(seed)).uniform(-1, 1, 4)
    OFF["o"] = q0 / np.array([g.alpha1, g.alpha1, g.alpha2, g.alpha2]); OFF["q0"] = q0
C.set_truth = set_truth
_obs0 = C.observe
C.observe = lambda gt, vg, rng, noise: _obs0(gt, np.asarray(vg, float) + OFF["o"], rng, noise)
import task_success as ts
def evaluate_task_q0(pf, truth_params, *, T, vg_max, rng, target=ts.TARGET, truth_geo=None):
    dec = ts.PlugInDecision(pf, T=T, vg_max=vg_max, target=target); v_star, pbel = dec.choose(rng); v_eff = v_star + OFF["o"]
    tg = truth_geo or ts.DeviceGeometry(truth_params, vg_max); occ = tg.env.query(v_eff); A, b, centre, rad = tg.target_polytope(target); u = tg.cgd @ v_eff
    d_reg = ts.distance_to_polytope(u, A, b); d_cen = float(np.linalg.norm(u - centre)) if centre is not None else float("nan")
    return {"success": bool(np.all(occ == np.asarray(target))), "p_belief": float(pbel), "d_region": d_reg, "d_centre": d_cen, "region_radius": rad, "reachable": centre is not None,
            "margin": (d_cen / rad) if (centre is not None and rad > 0) else float("nan"), "occupation": np.asarray(occ).tolist(), "v_star": np.asarray(v_star).tolist(), "offset_v": OFF["o"].tolist(), "q0": OFF["q0"].tolist()}
if Q0 > 0: ts.evaluate_task = evaluate_task_q0
C._STATS_BASE = os.path.join(out, f"prior_stats_m{m:g}")
C.RESAMPLE_RULE, C.TRUTH_MODE, C.INIT, C.CHANNEL = "tempered", "prior", "matched", "sampled"
C.N_PARTICLES, C.N_STEPS, C.PRIOR_SCALE, C.SWEEP_POINTS, C.BATCHED = 40, steps, S, 0, True
C.VG_RANGE = (0.0, 1.5 / 0.06); C.REJUV = []
os.makedirs(out, exist_ok=True)
for s in range(lo, hi + 1):
    if os.path.exists(f"{out}/claim1_samp_utB_seed{s}.json"): continue
    C.run_seed(s, "samp_utB", ["active"], out)
