# src/gz_tuning/experiment/claim3_timing_spec.py
"""Writes claim3_timing_spec.json: the pre-registration of the Claim 3 timing study, with file hashes, BEFORE the timed runs.  usage: python claim3_timing_spec.py [--verify]"""
import hashlib, json, os, sys
here = os.path.dirname(os.path.abspath(__file__)); F = ["claim1_timing.py", "claim3_timing_table.py", "claim1_rmse.py", "rejuvenation.py", "particle_filter.py", "kalman.py", "sigma_points.py", "candidate_search.py", "batched_fim.py"]
SPEC = {"version": "claim3-timing-1", "written_on": "2026-11-12", "status": "new claim (the old 'flat per-step cost' wording does not hold for the frozen configuration: rejuvenation re-evaluates the exact likelihood over all readings)",
 "design": "frozen primary configuration, active arm, 120 measurements, 7 rejuvenation checkpoints with 24 MH sweeps each; N = 40 and N = 80 particles; warm-up seed 2010 (JIT compilation, dropped) and 10 timed seeds 2011-2020 per N; one process at a time on an otherwise idle 2-core machine, single-threaded XLA/BLAS (the reproduce.sh settings); wall-clock of acquisition, filter update, resample, rejuvenation; diagnostics (snapshot, task evaluation) not timed. Timing only: no accuracy claim is made from these runs.",
 "predictions_that_can_fail": {"T1": "the per-step cost between checkpoints (acquisition + update + resample, non-checkpoint steps) is flat in t: log-log slope of the per-step median on t, and its 95% cluster-bootstrap CI over seeds, within +-0.3, at both N", "T2": "the rejuvenation cost at checkpoint t=120 is at least 3x that at t=10 (median over seeds), at both N (the move cost grows with the number of readings)", "T3": "the paired per-run cost ratio N=80 / N=40 lies in [1.6, 2.6]"},
 "reporting": "per-step curves by component, checkpoint costs, amortised cost per run and the rejuvenation share are reported whatever they show; no GP comparison is made (a GP is not measured here)", "hardware_note": "timings are for this sandbox hardware; absolute seconds are not portable, the shapes and ratios are the claim"}
h = {f: hashlib.sha1(open(os.path.join(here, f), "rb").read()).hexdigest() for f in F}
if "--verify" in sys.argv:
    old = json.load(open(os.path.join(here, "claim3_timing_spec.json"))); bad = [f for f in F if old["file_sha1"][f] != h[f]]; print("CLAIM3 SPEC MATCHES" if not bad else f"CHANGED: {bad}"); sys.exit(bool(bad))
json.dump({**SPEC, "file_sha1": h}, open(os.path.join(here, "claim3_timing_spec.json"), "w"), indent=1); print("written")

