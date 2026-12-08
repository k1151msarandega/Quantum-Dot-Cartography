# src/gz_tuning/experiment/claim1_timing.py
"""Claim 3 timing study (cost per measurement step against the number of readings t), around the UNCHANGED claim1_rmse.py.
Per step it records the wall-clock of: acquisition (select_next_measurement), filter update (pf.update), resample, and the rejuvenation move (only at checkpoints); diagnostics (snapshot, task evaluation) are NOT timed.
Writes timing_seed<seed>.json next to the usual result file.  Run on an idle machine, one process at a time; the first seed of a process includes JIT compilation and is a warm-up (dropped by claim3_timing_table.py).
usage: python claim1_timing.py <the usual claim1_rmse.py arguments>     (run from the experiment directory)"""
import os, sys
PATCH = '''
import time as _t, json as _json
TIMES, _cur = [], {}
def _timed(key, f):
    def g(*a, **k):
        t0 = _t.perf_counter(); r = f(*a, **k); _cur[key] = _cur.get(key, 0.0) + _t.perf_counter() - t0; return r
    return g
select_next_measurement = _timed("acq", select_next_measurement)
import particle_filter as _PF, rejuvenation as _RJ
_PF.RBParticleFilter.update = _timed("upd", _PF.RBParticleFilter.update); _PF.RBParticleFilter.resample = _timed("res", _PF.RBParticleFilter.resample); _RJ.rejuvenate = _timed("rej", _RJ.rejuvenate)
_orig_snapshot = snapshot
def snapshot(pf, n_meas):
    if _cur: TIMES.append({"t": len(TIMES) + 1, **{k: _cur.get(k, 0.0) for k in ("acq", "upd", "res", "rej")}}); _cur.clear()
    return _orig_snapshot(pf, n_meas)
_orig_run_seed = run_seed
def run_seed(seed, option_name, arms, out_dir):
    TIMES.clear(); _cur.clear(); t0 = _t.perf_counter(); r = _orig_run_seed(seed, option_name, arms, out_dir)
    if _cur: TIMES.append({"t": len(TIMES) + 1, **{k: _cur.get(k, 0.0) for k in ("acq", "upd", "res", "rej")}}); _cur.clear()
    _json.dump({"seed": int(seed), "N": N_PARTICLES, "steps": list(TIMES), "total_run_s": _t.perf_counter() - t0}, open(os.path.join(out_dir, f"timing_seed{seed}.json"), "w")); return r
'''
src = open("claim1_rmse.py").read(); marker = 'if __name__ == "__main__":'; assert src.count(marker) == 1
g = {"__name__": "__main__", "__file__": os.path.abspath("claim1_rmse.py")}
sys.argv = ["claim1_rmse.py"] + sys.argv[1:]; sys.path.insert(0, os.getcwd())
exec(compile(src.replace(marker, PATCH + "\n" + marker, 1), "claim1_rmse.py", "exec"), g)
