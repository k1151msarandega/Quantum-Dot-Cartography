# src/gz_tuning/experiment/claim1_offsets.py
"""EXPLORATORY gate-offset mismatch arm (appendix; not pre-registered; 20 seeds).  Wraps claim1_rmse.py WITHOUT changing it (so every pre-registration hash stays valid): the simulated device is observed at v + o and the plug-in
recommendation v* is judged by what it does on the true device, v* + o, where o = OFFSET_MAG * (random +-1 per gate, fixed per seed by rng(555000+seed)).  The filter is unaware of o (its likelihood and acquisition use v).
The offset magnitude is in gate-voltage units (gate box 0-25; the median target-region radius is about 5 in v units, 10-90% range 1.7-7.7).
usage: OFFSET_MAG=1.0 python claim1_offsets.py <the usual claim1_rmse.py arguments>      (run from the experiment directory)"""
import os, sys
import numpy as np
import task_success as ts
MAG = float(os.environ.get("OFFSET_MAG", "0")); OFF = {"o": np.zeros(4)}
_orig_eval = ts.evaluate_task
def evaluate_task_offset(pf, truth_params, *, T, vg_max, rng, target=ts.TARGET, truth_geo=None):
    """evaluate_task, with the recommendation applied to the true device at v* + o."""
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
'''
src = open("claim1_rmse.py").read(); marker = 'if __name__ == "__main__":'; assert src.count(marker) == 1
g = {"__name__": "__main__", "__file__": os.path.abspath("claim1_rmse.py"), "MAG": MAG, "OFF": OFF}
sys.argv = ["claim1_rmse.py"] + sys.argv[1:]; sys.path.insert(0, os.getcwd())
exec(compile(src.replace(marker, PATCH + "\n" + marker, 1), "claim1_rmse.py", "exec"), g)

