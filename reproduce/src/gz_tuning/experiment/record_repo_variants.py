# src/gz_tuning/experiment/record_repo_variants.py
"""One-time amendment (2026-11-13) for four frozen files whose repo copies differ in bytes from the copies hashed in frozen_config.json.
Why: the freeze hashed stripped working copies; the repo versions add docstrings, comments, type annotations, imports, and in two files extra
functions (noise_model.calibrate_*, qarray_env.make_default_ground_truth, a shape check in QArrayEnv.continuous_prediction).  The executable
code on the benchmark path was compared line by line and is the same; `reproduce.sh smoke` against smoke_reference.json is the numerical test.
usage (run once, from the repo root):  python src/gz_tuning/experiment/record_repo_variants.py   -> writes frozen_repo_variants.json next to it; commit it.
Line endings are normalised to LF before hashing so a Windows checkout and a Linux checkout agree."""
import hashlib, json, os, sys
G = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FILES = ["qarray_env.py", "noise_model.py", "local_candidates.py", "fim.py"]
def sha(p): return hashlib.sha1(open(p, "rb").read().replace(b"\r\n", b"\n")).hexdigest()
out = {"amended_on": "2026-11-13", "note": "repo copies of files hashed in frozen_config.json from stripped working copies; see record_repo_variants.py", "sha1_lf": {}}
def find(f):
    hits = [os.path.join(r, f) for r, _, fs in os.walk(G) if f in fs and "__pycache__" not in r]
    assert len(hits) == 1, (f, hits); return hits[0]
for f in FILES:
    out["sha1_lf"][f] = sha(find(f)); print(f, out["sha1_lf"][f])
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "frozen_repo_variants.json"), "w"), indent=1)
