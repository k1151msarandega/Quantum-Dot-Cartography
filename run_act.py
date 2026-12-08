#!/usr/bin/env python3
"""Run ACT on a simulated device:  python run_act.py [--seed N] [--compare]"""
import argparse
import contextlib
import json
import sys
import warnings
from pathlib import Path

from act import run


class _Quiet:
    """Drop QArray's repeated solver warning, pass everything else through."""

    def __init__(self, out):
        self.out, self.buf = out, ""

    def write(self, text):
        self.buf += text
        *lines, self.buf = self.buf.split("\n")
        for line in lines:
            if not line.startswith("Warning: The default nor thresholded"):
                self.out.write(line + "\n")
        return len(text)

    def flush(self):
        self.out.flush()


def main():
    # Expected when both proposal and current likelihood are -inf; the move is rejected.
    warnings.filterwarnings("ignore", message="invalid value encountered in subtract")
    ap = argparse.ArgumentParser(description="Run ACT on a simulated quantum dot device")
    ap.add_argument("--seed", type=int, default=2000, help="selects the simulated device")
    ap.add_argument("--steps", type=int, default=120, help="number of measurements")
    ap.add_argument("--particles", type=int, default=40)
    ap.add_argument("--compare", action="store_true", help="also run the Sobol baseline")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    console = sys.stdout

    def progress(step, steps):
        if step % 10 == 0 or step == steps:
            print(f"  {step}/{steps} measurements", file=console, flush=True)

    for strategy in ["act", "sobol"] if a.compare else ["act"]:
        print(f"Running {strategy} (seed {a.seed})", flush=True)
        with contextlib.redirect_stdout(_Quiet(console)):
            res = run(a.seed, a.steps, a.particles, strategy, progress)
        path = out / f"{strategy}_seed{a.seed}.json"
        path.write_text(json.dumps(res), encoding="utf-8")
        print(f"\n  {'parameter':18s}{'truth':>9s}{'estimate':>10s}{'sd':>9s}")
        for name, t, e, s in zip(res["parameters"], res["truth"], res["estimate"], res["estimate_sd"]):
            print(f"  {name:18s}{t:9.4f}{e:10.4f}{s:9.4f}")
        print(f"  error (nRMSE, prior SD units): {res['nrmse']:.3f}")
        print(f"  target (1,1,1,1) reached: {res['target_reached']}")
        print(f"  saved {path}\n")


if __name__ == "__main__":
    main()
