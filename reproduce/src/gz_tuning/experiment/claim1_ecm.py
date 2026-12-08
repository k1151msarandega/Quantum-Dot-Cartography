# src/gz_tuning/experiment/claim1_ecm.py
"""EXPLORATORY E_cm-marginalising filter (see ecm_marginal.py) around the UNCHANGED claim1_rmse.py (so every pre-registration hash stays valid).
Environment: ECM_GRID = comma list of E_cm values the filter's particles are spread over (default "0.3" = the ordinary filter); TRUTH_ECM = the simulated device's E_cm (default 0.3).
usage: ECM_GRID=0.15,0.2,0.25,0.3,0.35,0.4,0.45 TRUTH_ECM=0.39 python claim1_ecm.py <the usual claim1_rmse.py arguments>      (run from the experiment directory)"""
import os, re, sys
import numpy as np
import ecm_marginal as EM
import rejuvenation
GRID = [float(x) for x in os.environ.get("ECM_GRID", "0.3").split(",")]; TRUTH_ECM = float(os.environ.get("TRUTH_ECM", "0.3"))
EM.install(GRID); rejuvenation.rejuvenate = EM.rejuvenate_ecm
src = open("claim1_rmse.py").read()
src, n = re.subn(r"(sample_prior_truth\(sp, strata, )E_cm_intra1=0\.3, E_cm_intra2=0\.3,(\s*rng=np\.random\.default_rng\(10_000)", r"\1E_cm_intra1=TRUTH_ECM, E_cm_intra2=TRUTH_ECM,\2", src); assert n == 1, n
marker = 'if __name__ == "__main__":'; assert src.count(marker) == 1
PATCH = """
_orig_build_pf = build_pf
def build_pf(rng, options): return EM.assign_grid(_orig_build_pf(rng, options))
_orig_snapshot = snapshot
def snapshot(pf, n_meas):
    s = _orig_snapshot(pf, n_meas); w = np.array([p.weight for p in pf.particles], float); w /= w.sum(); e = np.array([p.kalman.E_cm_intra1 for p in pf.particles], float)
    m = float((w * e).sum()); s["ecm_mean"], s["ecm_sd"] = m, float(np.sqrt((w * (e - m) ** 2).sum())); return s
"""
g = {"__name__": "__main__", "__file__": os.path.abspath("claim1_rmse.py"), "EM": EM, "TRUTH_ECM": TRUTH_ECM}
sys.argv = ["claim1_rmse.py"] + sys.argv[1:]; sys.path.insert(0, os.getcwd())
exec(compile(src.replace(marker, PATCH + "\n" + marker, 1), "claim1_rmse.py", "exec"), g)
