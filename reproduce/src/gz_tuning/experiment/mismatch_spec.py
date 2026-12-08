# src/gz_tuning/experiment/mismatch_spec.py
"""Writes mismatch_spec.json: the pre-registration of the model-mismatch curve, with file hashes, BEFORE any mismatch run.  usage: python mismatch_spec.py [--verify]"""
import hashlib, json, sys, os
here = os.path.dirname(os.path.abspath(__file__)); F = ["claim1_rmse.py", "rejuvenation.py", "mismatch_curve_table.py", "ref_sampler.py", "particle_filter.py", "kalman.py", "task_success.py", "noise_model.py"]
SPEC = {"version": "mismatch-1", "written_on": "2026-11-05", "seeds": "2000-2059 (active arm, N=40, 7 rejuvenation checkpoints; frozen method configuration otherwise)",
 "amendment_to_freeze": "2026-11-05, AFTER the frozen fresh primary run and before any mismatch run: claim1_rmse.py gains --filter_sigma_mult (filter's assumed readout sigma, default 1.0) and rejuvenation.rejuvenate gains sigma= (default 0.05). Defaults leave behaviour unchanged: a standalone rerun of seed 2000 reproduces the stored fresh-primary active arm exactly (m2 5.827977121737931, identical readings). So the matched row is the stored active arm. freeze.py --verify therefore now reports a mismatch for claim1_rmse.py and rejuvenation.py; the method hashes of the primary run are the ones in frozen_config.json.",
 "what_is_varied": "ONLY the filter's assumptions (its likelihood, R matrix, Kalman/unscented model, acquisition and rejuvenation moves); the simulated device and sensor stay at E_cm 0.3, T 100, sigma 0.05. The prior is unchanged.",
 "rows": {"E_cm_intra": ["x0.5", "x0.7", "x0.9", "x1.1", "x1.3", "x1.5"], "T": ["x0.5", "x2"], "readout_sigma": ["x0.5", "x2"], "matched": "stored fresh_primary active arm"},
 "break_criteria_at_n120": {"B1": "10%-trimmed mean m2 (all 60 truths) > 10", "B2": "nominal-90% coverage < 0.75 for any of the five parameters (all 60 truths)", "B3": "plug-in task success lower than the matched row by more than 0.05 (reachable truths)", "row_breaks_if": "any of B1, B2, B3"},
 "predictions_that_can_fail": ["P-a: E_cm errors of >= 30% in either direction break the row through B1 or B2 (calibration), but not through B3 (task success is robust, as in the dev study).", "P-b: T x0.5 and x2 do not break any row.", "P-c: readout sigma x0.5 (overconfident) breaks B1/B2 more than sigma x2 (conservative).", "P-d: an E_cm error of +-10% does not break B3."],
 "reporting": "all rows reported whether or not they break; paired differences vs the matched row with 95% bootstrap CIs over seeds; no row is rerun or retuned after seeing results; effects across n and rows are directional.",
 "not_in_scope": "telegraph, latching and offset mismatch: roadmap / exploratory 20-seed appendix"}
h = {f: hashlib.sha1(open(os.path.join(here, f), "rb").read()).hexdigest() for f in F}
if "--verify" in sys.argv:
    old = json.load(open(os.path.join(here, "mismatch_spec.json"))); bad = [f for f in F if old["file_sha1"][f] != h[f]]; print("MISMATCH SPEC MATCHES" if not bad else f"CHANGED: {bad}"); sys.exit(bool(bad))
json.dump({**SPEC, "file_sha1": h}, open(os.path.join(here, "mismatch_spec.json"), "w"), indent=1); print("written", hashlib.sha1(json.dumps(h, sort_keys=True).encode()).hexdigest())

