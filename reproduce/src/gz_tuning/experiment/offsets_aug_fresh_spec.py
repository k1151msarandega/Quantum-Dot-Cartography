# src/gz_tuning/experiment/offsets_aug_fresh_spec.py
"""Writes offsets_aug_fresh_spec.json: pre-registration of the one fresh-seed test of the augmented-state offsets filter, with file hashes, BEFORE the runs.  usage: python offsets_aug_fresh_spec.py [--verify]"""
import hashlib, json, os, sys
here = os.path.dirname(os.path.abspath(__file__)); F = ["offsets_aug.py", "claim1_offsets_aug.py", "offsets_aug_table.py", "offsets_aug_spec.py", "offsets_remedy.py", "claim1_rmse.py", "rejuvenation.py", "particle_filter.py", "sigma_points.py", "kalman.py", "ref_sampler.py", "task_success.py"]
SPEC = {"version": "offsets-aug-fresh-1", "written_on": "2026-11-08", "status": "EXPLORATORY NEW VARIANT (not the frozen primary method); frozen method files are wrapped, never edited",
 "stopping_rule_result": "dev seeds 100-109, offsets_aug_spec.json rule: trimmed m2 8.3 (< 10), minimum offset coverage 0.90 (>= 0.75) -> PASS. Same dev run: nominal filter trimmed m2 3401, offset belief fixed at zero; success 0.80 in both rows; paired log2 margin ratio -2.75 [-4.37, -1.78].",
 "disclosure": "the configuration (prior sd 2 on each offset, lambda 0.25, N=40, 24 sweeps at checkpoints 10,20,40,60,80,100,120) was fixed after one pilot on dev seeds 100-101 and not changed afterwards; attempt 1 (labels only) failed on the same dev seeds. The exact 9-D posterior and Fisher diagnostics used the dev readings. Seeds 2000-2019 were used for the descriptive offsets arm; seeds 2100-2139 have not been used for any offsets work.",
 "design": "seeds 2100-2139; rows: offset magnitude 1 and 2 (random sign per gate, rng(555000+seed)), each with the AUGMENTED filter (prior sd 2) and the NOMINAL filter (zero offsets assumed); plus magnitude 0 with the augmented and the nominal filter (cost of not knowing the offsets); paired by seed; same hardware and same session for all rows",
 "predictions_that_can_fail": {
  "O1": "at magnitude 1 and 2 the augmented filter passes: trimmed (10%) mean m2 <= 10, every device parameter's 90% coverage >= 0.75, and every offset's 90% coverage >= 0.75 (pooled over the 40 seeds); the nominal rows are the control and must break (trimmed m2 > 10)",
  "O2": "plug-in success at n=120 (reachable seeds) of the augmented filter is not lower than the nominal row by more than 0.05, at both magnitudes",
  "O3": "paired median log2(margin augmented / margin nominal) < 0 with the 95% cluster-bootstrap CI excluding 0 at both magnitudes (directional: two tests)",
  "O4": "at magnitude 0 the augmented filter passes the same calibration criteria on the device parameters (the cost of not knowing the offsets does not break calibration)"},
 "descriptive_not_predicted": "runtime (augmented/nominal), E_c posterior SD ratio at magnitude 0, offset posterior SD and error by gate, margin at magnitude 0",
 "reporting": "all rows reported; no tuning after the first run; a failed prediction is reported as failed; the table script offsets_aug_table.py is hashed here",
 "known_limitations": "the acquisition information is computed on the theta marginal (offset uncertainty does not drive acquisition); offsets are assumed constant and unconstrained by a prior beyond N(0, 2^2) per gate; the generator's offsets are +-m exactly (signs random), a prior matched to magnitude m would be sharper"}
h = {f: hashlib.sha1(open(os.path.join(here, f), "rb").read()).hexdigest() for f in F}
if "--verify" in sys.argv:
    old = json.load(open(os.path.join(here, "offsets_aug_fresh_spec.json"))); bad = [f for f in F if old["file_sha1"][f] != h[f]]; print("FRESH SPEC MATCHES" if not bad else f"CHANGED: {bad}"); sys.exit(bool(bad))
json.dump({**SPEC, "file_sha1": h}, open(os.path.join(here, "offsets_aug_fresh_spec.json"), "w"), indent=1); print("written")
