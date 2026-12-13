"""EXPLORATORY (not pre-registered). Cold-start sweep: widen the lever-arm (alpha) and cross-capacitance prior SDs by a factor m relative to the
paper's primary prior (benchmark v2, prior scale 2). Runs only the first N readings of the primary active arm (no rejuvenation before n=10).
Arm A: devices are drawn from the same widened prior as the filter's prior (calibrated).   Arm B: devices from the paper's prior (truth_m=1), filter prior widened.
usage:  python cold_start_sweep.py <m> <seed_lo> <seed_hi> <out_dir> [steps=5] [truth_m=m]
  Arm A, 5x:  python cold_start_sweep.py 5 2000 2199 out/A_5x
  Arm B, 5x:  python cold_start_sweep.py 5 2000 2059 out/B_5x 5 1
  baseline (paper prior, 1x) is Arm A with m=1."""
import json, os, sys
import numpy as np
import _setup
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
C.set_truth = set_truth
C._STATS_BASE = os.path.join(out, f"prior_stats_m{m:g}")
C.RESAMPLE_RULE, C.TRUTH_MODE, C.INIT, C.CHANNEL = "tempered", "prior", "matched", "sampled"
C.N_PARTICLES, C.N_STEPS, C.PRIOR_SCALE, C.SWEEP_POINTS, C.BATCHED = 40, steps, S, 0, True
C.VG_RANGE = (0.0, 1.5 / 0.06); C.REJUV = []
os.makedirs(out, exist_ok=True)
for s in range(lo, hi + 1):
    if os.path.exists(f"{out}/claim1_samp_utB_seed{s}.json"): continue
    C.run_seed(s, "samp_utB", ["active"], out)
