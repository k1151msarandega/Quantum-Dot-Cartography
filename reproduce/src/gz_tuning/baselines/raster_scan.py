from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import qmc

from qarray_env import N_GATE


def _joint_grid(vg_range, n_points_per_gate):
    axis = np.linspace(vg_range[0], vg_range[1], n_points_per_gate)
    return np.array(list(itertools.product(axis, repeat=N_GATE)), dtype=np.float64)


def _alternating_grid(vg_range, n_points_per_gate, *, n_alternations=4):
    axis = np.linspace(vg_range[0], vg_range[1], n_points_per_gate)
    mid = float(np.mean(vg_range))
    grid_2d = np.array(list(itertools.product(axis, repeat=2)), dtype=np.float64)
    points = []
    for _ in range(n_alternations):
        for (v0, v1) in grid_2d:
            points.append([v0, v1, mid, mid])
        for (v2, v3) in grid_2d:
            points.append([mid, mid, v2, v3])
    return np.array(points, dtype=np.float64)


def build_raster_grid(vg_range=(0.0, 15.0), n_points_per_gate=20, *, mode="alternating",
                      n_alternations=4, budget=None, seed=0):
    """mode:
      "joint" / "alternating": original definitions (grid walked in order; with a short
          budget, "alternating" only ever covers the first rows of DQD-1's 2D grid).
      "alternating_strided": the same alternating DQD-1/DQD-2 2D grids, but the `budget`
          points are spread EVENLY through one DQD-1 pass + one DQD-2 pass (stride, not prefix),
          so a short budget still covers both DQDs across the full voltage range.
      "sobol4d": `budget` scrambled-Sobol points over the full 4D range (a blind,
          space-filling baseline with no belief information).
    """
    if mode == "joint":
        return _joint_grid(vg_range, n_points_per_gate)
    if mode == "alternating":
        return _alternating_grid(vg_range, n_points_per_gate, n_alternations=n_alternations)
    if mode == "alternating_strided":
        if budget is None:
            raise ValueError("budget required")
        full = _alternating_grid(vg_range, n_points_per_gate, n_alternations=1)
        n2d = n_points_per_gate ** 2
        dqd1, dqd2 = full[:n2d], full[n2d:2 * n2d]   # one pass over each DQD's 2D grid

        def _spread(block, k):
            return block[np.unique(np.round(np.linspace(0, len(block) - 1, k)).astype(int))]

        a = _spread(dqd1, (budget + 1) // 2)
        b = _spread(dqd2, budget // 2)
        out = []                                      # interleave so a truncated run still touches both
        for i in range(max(len(a), len(b))):
            if i < len(a):
                out.append(a[i])
            if i < len(b):
                out.append(b[i])
        return np.array(out)
    if mode == "sobol4d":
        if budget is None:
            raise ValueError("budget required")
        m = int(np.ceil(np.log2(max(budget, 2))))
        pts = qmc.Sobol(d=N_GATE, scramble=True, seed=seed).random_base2(m)[:budget]
        return vg_range[0] + pts * (vg_range[1] - vg_range[0])
    raise ValueError(f"Unknown mode {mode!r}")

