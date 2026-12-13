"""Gaussian charge-sensor readout noise."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .qarray_env import N_DOT


@dataclass(frozen=True)
class GaussianReadoutNoise:
    sigma: float

    def sample(self, true_value: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        true_value = np.asarray(true_value, dtype=np.float64)
        return true_value + rng.normal(loc=0.0, scale=self.sigma, size=true_value.shape)

    def R_matrix(self) -> np.ndarray:
        return np.eye(N_DOT) * (self.sigma ** 2)
