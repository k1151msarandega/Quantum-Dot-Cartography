# src/gz_tuning/experiment/claim1_offsets_remedy.py
"""EXPLORATORY: the offset-marginalising filter (offsets_remedy.py) on the gate-offset generator of claim1_offsets.py, around the UNCHANGED claim1_rmse.py.
Environment: OFFSET_MAG = magnitude of the simulated device's per-gate offsets (random sign per gate, fixed per seed by rng(555000+seed); 0 = none);  OFFSET_PRIOR_SD = the filter's prior sd for each offset (0 = the ordinary filter that assumes zero offsets).
usage: OFFSET_MAG=1 OFFSET_PRIOR_SD=2 python claim1_offsets_remedy.py <the usual claim1_rmse.py arguments>      (run from the experiment directory)"""
import os, sys
import numpy as np
import task_success as ts
import offsets_remedy as OR
MAG = float(os.environ.get("OFFSET_MAG", "0")); PSD = float(os.environ.get("OFFSET_PRIOR_SD", "0")); OFF = {"o": np.zeros(4)}
OR.install(PSD)
def evaluate_task_offset(pf, truth_params, *, T, vg_max, rng, target=ts.TARGET, truth_geo=None):
    """evaluate_task, with the recommendation applied to the true device at v* + o_true."""
    dec = ts.PlugInDecision(pf, T=T, vg_max=vg_max, target=target); v_star, pbel = dec.choose(rng); v_eff = v_star + OFF["o"]
    tg = truth_geo or ts.DeviceGeometry(truth_params, vg_max); occ = tg.env.query(v_eff); A, b, centre, rad = tg.target_polytope(target); u = tg.cgd @ v_eff
    d_reg = ts.distance_to_polytope(u, A, b); d_cen = float(np.linalg.norm(u - centre)) if centre is not None else float("nan")
    return {"success": bool(np.all(occ == np.asarray(target))), "p_belief": float(pbel), "d_region": d_reg, "d_centre": d_cen, "region_radius": rad, "reachable": centre is not None,
            "margin": (d_cen / rad) if (centre is not None and rad > 0) else float("nan"), "occupation": np.asarray(occ).tolist(), "v_star": np.asarray(v_star).tolist(), "offset": OFF["o"].tolist()}
if MAG > 0: ts.evaluate_task = evaluate_task_offset
PATCH = '''
if MAG > 0:
    _orig_set_truth, _orig_observe = set_truth, observe
    def set_truth(seed):
        out = _orig_set_truth(seed); OFF["o"] = MAG * np.random.default_rng(555_000 + int(seed)).choice([-1.0, 1.0], size=4); return out
    def observe(gt, vg, rng, noise): return _orig_observe(gt, np.asarray(vg, float) + OFF["o"], rng, noise)
_orig_build_pf = build_pf
def build_pf(rng, options):
    pf = OR.assign_offsets(_orig_build_pf(rng, options), rng)
    if os.environ.get("OFFSET_INIT") == "truth":
        for q in pf.particles: q.kalman.o = np.array(OFF["o"], float)
    return pf
_orig_snapshot = snapshot
def snapshot(pf, n_meas):
    s = _orig_snapshot(pf, n_meas); w = np.array([p.weight for p in pf.particles], float); w /= w.sum(); o = np.stack([OR._o(p) for p in pf.particles]); m = w @ o
    s["off_mean"], s["off_sd"] = m.tolist(), np.sqrt(w @ (o - m) ** 2).tolist(); return s
'''
src = open("claim1_rmse.py").read(); marker = 'if __name__ == "__main__":'; assert src.count(marker) == 1
g = {"__name__": "__main__", "__file__": os.path.abspath("claim1_rmse.py"), "MAG": MAG, "OFF": OFF, "OR": OR}
sys.argv = ["claim1_rmse.py"] + sys.argv[1:]; sys.path.insert(0, os.getcwd())
exec(compile(src.replace(marker, PATCH + "\n" + marker, 1), "claim1_rmse.py", "exec"), g)
