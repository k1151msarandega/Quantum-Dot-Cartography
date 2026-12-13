"""EXPLORATORY. Step-by-step trace of one Arm B (widened-filter) seed from saved sweep output: reading location v_t, reading y_t, per-parameter posterior-mixture SD,
|error|/SD, the plug-in recommendation v*, success and margin after each scored step.
usage: python trace_seed.py <B_m5 dir> [seed]     (no seed: the reachable device with the median n=5 margin - a pre-stated rule; the paper-style default)
Parameter order: [E_c1, E_c2, alpha1, alpha2, C_cross].  The per-step particle cloud is not stored, so mixture SDs are shown; n=4 is not task-scored."""
import sys
import numpy as np
from _setup import load_runs, snap
R = load_runs(sys.argv[1])
reach = [R[s] for s in sorted(R) if R[s]["task_ref"]["reachable"]]
if len(sys.argv) > 2: r = R[int(sys.argv[2])]
else:
    mg = np.array([snap(x, 5)["task"]["margin"] for x in reach]); r = reach[np.argsort(mg)[len(mg) // 2]]
print(f"seed {r['seed']} ({len(reach)} reachable devices)  truth [Ec1,Ec2,a1,a2,cc] = {np.round(r['truth'], 4)}  target-region radius {r['task_ref']['region_radius']:.3f}")
lg = r["arm_logs"]["active"]
def line(n, s, t, v=None, y=None):
    sd = np.array(s["sigma"]); z = np.abs(np.array(s["err"])) / sd
    tt = f"{np.round(t['v_star'], 1)}  success={t['success']} margin={t['margin']:.2f}" if t else "(not task-scored)"
    print(f" n={n} | v_t={np.round(v, 1) if v is not None else '-'} | y_t={np.round(y, 2) if y is not None else '-'}\n      SD={np.round(sd, 3)}  |err|/SD={np.round(z, 1)}\n      v*={tt}")
line(0, r["prior"], r["prior"]["task"])
for n in range(1, 6):
    s = snap(r, n); v, y = lg[n - 1]; line(n, s, s.get("task"), v, y)
