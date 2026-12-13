"""Shared setup for the exploratory scripts: locates the repo's reproduce/ code (no environment variable needed) and small analysis helpers."""
import glob, json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
GZ = Path(os.environ.get("GZ", HERE.parent / "reproduce" / "src" / "gz_tuning"))   # override only if the layout differs
for sub in ("experiment", "", "acquisition", "baselines", "belief", "control", "init", "simulator"):
    sys.path.insert(0, str(GZ / sub))

VMAX = 1.5 / 0.06          # gate box upper bound used by every benchmark here (box is [0, 25]^4)

def load_runs(d):
    """{seed: result-json} for every per-seed file in a sweep directory."""
    out = {}
    for f in glob.glob(f"{d}/claim1_samp_utB_seed*.json"):
        r = json.load(open(f)); out[r["seed"]] = r
    return out

def snap(r, n):
    """Filter snapshot after n readings (primary 'active' arm)."""
    return next(s for s in r["arms"]["active"] if s["n"] == n)

def task(r, n):
    """Task-success record after n readings (n=0: the un-updated prior belief). Only n in 0,1,2,3,5,... are scored."""
    return r["prior"]["task"] if n == 0 else snap(r, n)["task"]

def boot(v, f=np.mean, B=4000, seed=0):
    """Point estimate and 95% percentile-bootstrap CI of f over v."""
    rng = np.random.default_rng(seed); v = np.asarray(v, float); v = v[np.isfinite(v)]
    b = [f(v[rng.integers(0, len(v), len(v))]) for _ in range(B)]
    return f(v), np.percentile(b, 2.5), np.percentile(b, 97.5)
