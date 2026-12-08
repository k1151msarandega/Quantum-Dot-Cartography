# src/gz_tuning/experiment/offsets_aug_spec.py
"""Writes offsets_aug_spec.json: the STOPPING RULE for the offsets-remedy second attempt, fixed BEFORE any augmented-filter code was written.  usage: python offsets_aug_spec.py [--verify]"""
import hashlib, json, os, sys
here = os.path.dirname(os.path.abspath(__file__)); F = ["offsets_remedy.py", "claim1_offsets_remedy.py", "offsets_aug.py", "claim1_offsets_aug.py", "claim1_rmse.py", "rejuvenation.py", "sigma_points.py", "kalman.py"]
SPEC = {"version": "offsets-aug-1", "written_on": "2026-11-08", "status": "EXPLORATORY; the frozen method files are wrapped, never edited",
 "first_attempt_disclosure": "attempt 1 (SMC-only offset labels, prior SD 2) was piloted on dev seeds 100-101 at N=40 and N=120 and failed to calibrate (m2 749/27773 at N=40, 397/253 at N=120); labels started at the true offsets work (m2 5.4/15.8). Offsets-exploration seeds 2000-2019 were used for the descriptive offsets arm only.",
 "diagnostics_first": ["Fisher spectrum at truth in 9-D, coordinates (log E_c1, log E_c2, log a1, log a2, log C_cross, b1..b4) with b = alpha*o, on dev seeds 100-101", "exact 9-D tempered-SMC reference posterior on the readings of dev seeds 100-101: broad/multimodal => irreducible, tight around truth => augmentation is the principled fix"],
 "candidate_fix": "offsets augment the Gaussian state (9-D, in b coordinates); the unscented/EKF layer updates them like the other parameters",
 "stopping_rule": {"dev_seeds": "100-109", "offset_magnitude": 1.0, "n": 120, "pass": "trimmed (10%) mean m2 < 10 AND every offset's 90% central-interval coverage >= 0.75 (pooled over the ten seeds; 'offset' = o_g for each of the four gates, the posterior of o = b/alpha)",
   "if_pass": "one run on seeds 2100-2139 (not used for any offsets work), MAG 1 and 2, with nominal-filter control; predictions and code hashes written before it; all rows reported",
   "if_fail": "file as a negative result with the oracle-label control, the Fisher spectrum and the reference posterior; remedy goes to the roadmap",
   "no_tuning": "one fixed configuration is tried on the ten dev seeds; if it fails, no retuning on 100-109 (a second configuration would need a new spec and would be disclosed)"},
 "alternative_if_posterior_broad": "protocol mode: a short per-gate 1-D calibration scan before tuning; reported separately because it costs measurements",
 "time_box": "Nov 8-9",
 "amendment_2026-11-08": "diagnostics done first (offsets_fisher.py, offsets_ref.py: exact 9-D posterior is informative and covers the truth on dev seeds 100 and 101; the attempt-1 filter was far off and overconfident). THEN the augmented filter (offsets_aug.py) was written and piloted ONCE on dev seeds 100 and 101 before the ten-seed test: m2 10.6 / 17.6, nRMSE 0.076 / 0.052 (attempt 1: 749 / 27773, 0.74 / 1.15). The configuration (prior sd 2, lambda 0.25, N=40, 24 sweeps at the 7 checkpoints) is frozen at this point; the stopping-rule test below uses ALL of seeds 100-109 (including the two pilot seeds, rerun with the final wrapper) and no further tuning. Added to the hash list: offsets_aug.py, claim1_offsets_aug.py, sigma_points.py, kalman.py."}
h = {f: hashlib.sha1(open(os.path.join(here, f), "rb").read()).hexdigest() for f in F}
if "--verify" in sys.argv:
    old = json.load(open(os.path.join(here, "offsets_aug_spec.json"))); bad = [f for f in F if old["file_sha1"][f] != h[f]]; print("SPEC MATCHES" if not bad else f"CHANGED: {bad}"); sys.exit(bool(bad))
json.dump({**SPEC, "file_sha1": h}, open(os.path.join(here, "offsets_aug_spec.json"), "w"), indent=1); print("written")
