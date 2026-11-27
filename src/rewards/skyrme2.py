"""Two-body Skyrme interaction energy."""

import math
from typing import Mapping

import torch

from physics.skyrme import interaction_density
from rewards.base import BaseReward


class Skyrme2EnergyReward(BaseReward):
    """Return U2_C = (t1/2) * sum_{i in C} rho_i.

    rho_i is the Gaussian interaction density in Eq. (3.9) of
    arXiv:nucl-th/9803035. The factor 1/2 counts each two-body interaction once,
    matching the Hamiltonian in Eq. (3.17). A negative t1 is attractive.

    ``t1`` has units of energy times volume, and ``alpha`` has units of inverse
    length squared. Reads "spacetime" (B, N, 4) at a common rest-frame time
    within each cluster. All nucleons contribute, independently of charge.
    Returns raw totals (B, N) indexed by cluster ID, with unused slots zero.
    """

    def __init__(self, t1: float, alpha: float) -> None:
        super().__init__()
        if not math.isfinite(t1):
            raise ValueError("t1 must be finite")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        self.t1 = float(t1)
        self.alpha = float(alpha)

    def forward(
        self,
        nucleons: Mapping[str, torch.Tensor],
        clusters: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        density = interaction_density(nucleons["spacetime"], clusters, mask, self.alpha)
        particle_energy = 0.5 * self.t1 * density
        safe_ids = torch.where(mask & (clusters >= 0), clusters, 0)
        return torch.zeros_like(particle_energy).scatter_add(
            1, safe_ids, particle_energy
        )
