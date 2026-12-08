# src/gz_tuning/experiment/patch_fresh_records.py
"""Post-hoc handling of records whose task evaluation raised InfeasibleDeviceParamsError (the hashed baseline scripts are NOT edited; this writes patched COPIES and a log).
(1) MAP baselines (baselines_map.py): an estimate theta_hat that the simulator cannot build as a device is a failed recommendation -> task = {success: False, margin: NaN, patched: 'infeasible estimate'}.
(2) Reference Bayes decision (partB_prefix.py): the PlugInDecision over 100 posterior draws crashed because at least one draw is not simulator-buildable.  The benchmark prior is truncated to buildable devices,
    so the decision is recomputed from the STORED draws with the unbuildable ones dropped (same rng, same rule) -> ref_bayes with patched: 'dropped k unbuildable draws'.
Every patched record is listed in <out>/patch_log.json so the paper can state how many records and which.   usage: python patch_fresh_records.py <map_dir> <map_out> <pb_dir> <pb_out>"""
import glob, json, os, sys
from types import SimpleNamespace as NS
import numpy as np
import claim1_rmse as C
import task_success as TS
from kalman import vector_to_params
from qarray_env import QArrayEnv
map_dir, map_out, pb_dir, pb_out = sys.argv[1:5]; log = {"map": [], "pb": []}
for d in (map_out, pb_out): os.makedirs(d, exist_ok=True)
for f in sorted(glob.glob(f"{map_dir}/map_*_seed*.json")):
    r = json.load(open(f))
    for k, v in r["est"].items():
        if "success" not in v["task"]:
            log["map"].append({"file": os.path.basename(f), "estimate": k, "error": v["task"].get("error", "")[:100]}); v["task"] = {"success": False, "margin": float("nan"), "patched": "infeasible estimate"}
    json.dump(r, open(os.path.join(map_out, os.path.basename(f)), "w"))
C.TRUTH_MODE, C.PRIOR_SCALE = "prior", 2.0; C.VG_RANGE = (0.0, 1.5 / 0.06); VMAX = C.VG_RANGE[1]
def belief(th): return NS(particles=[NS(weight=1.0 / len(th), kalman=NS(params=vector_to_params(np.asarray(t, float), E_cm_intra1=0.3, E_cm_intra2=0.3))) for t in th])
for f in sorted(glob.glob(f"{pb_dir}/pb_seed*.json")):
    r = json.load(open(f)); C.set_truth(r["seed"])
    for n, x in r["n"].items():
        if "success" in x["ref_bayes"] and "error" not in x["ref_bayes"]: continue
        keep = []
        for t in x["draws"]:
            try: QArrayEnv(vector_to_params(np.asarray(t, float), E_cm_intra1=0.3, E_cm_intra2=0.3)); keep.append(t)
            except Exception: pass
        x["ref_bayes"] = {**TS.evaluate_task(belief(keep), C.GROUND_TRUTH, T=C.T, vg_max=VMAX, rng=np.random.default_rng(777_000 + int(n))), "patched": f"dropped {len(x['draws']) - len(keep)} unbuildable draws"}
        log["pb"].append({"seed": r["seed"], "n": int(n), "dropped": len(x["draws"]) - len(keep)})
    json.dump(r, open(os.path.join(pb_out, os.path.basename(f)), "w"))
json.dump(log, open(os.path.join(pb_out, "patch_log.json"), "w"), indent=1); print("patched MAP estimates:", len(log["map"]), "| patched reference-Bayes records:", len(log["pb"]), [(p["seed"], p["n"], p["dropped"]) for p in log["pb"]])

