from __future__ import annotations

import numpy as np

from .bald import compute_ig_bald
from .fim import compute_ig_fim
from .kalman import DEFAULT_SCALE


def compute_ig_total(pf, vg, R, *, w_discrete, w_continuous, T=0.05, scale=DEFAULT_SCALE,
                     envs=None, x0_bases=None, return_parts=False):
    if scale.shape[0] != next(iter(pf.particles)).kalman.mu.shape[0]:
        raise ValueError("scale does not match the tracked parameter dimension.")
    ig_bald = compute_ig_bald(pf, vg, T=T, envs=envs)
    ig_fim = compute_ig_fim(pf, vg, R, T=T, scale=scale, x0_bases=x0_bases)
    total = w_discrete * ig_bald + w_continuous * ig_fim
    return (total, ig_bald, ig_fim) if return_parts else total
