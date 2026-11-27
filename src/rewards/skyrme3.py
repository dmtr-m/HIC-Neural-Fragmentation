"""Density-power Skyrme interaction energy based on Eq. (3.12)."""

import math
from typing import Mapping

import torch

from physics.skyrme import interaction_density
from rewards.base import BaseReward


class Skyrme3EnergyReward(BaseReward):
    """Return U3_C = t_gamma/(gamma+1)**(5/2) * sum_{i in C} rho_i**gamma.

    Eq. (3.12) of arXiv:nucl-th/9803035 defines the single-particle field
    t_gamma/(gamma+1)**(3/2) * rho_i**gamma. We use the density-functional energy
    convention: integrating the field with respect to density adds 1/(gamma+1).
    This returns fragment interaction energy, rather than a sum of fields.

    rho_i excludes self-interactions and other clusters. This density-power
    approximation can contribute to two-nucleon fragments; it does not impose
    the distinct-triplet restriction of Eq. (3.11). Isolated nucleons give zero.

    ``alpha`` has units of inverse length squared, ``gamma`` is a positive
    density exponent, and ``t_gamma`` has units of energy * length**(3*gamma).
    A positive t_gamma is repulsive. Reads "spacetime" (B, N, 4) at a common
    rest-frame time within each cluster. Returns raw totals (B, N) indexed by
    cluster ID, with unused slots zero.
    """

    def __init__(self, t_gamma: float, alpha: float, gamma: float) -> None:
        super().__init__()
        if not math.isfinite(t_gamma):
            raise ValueError("t_gamma must be finite")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if not math.isfinite(gamma) or gamma <= 0:
            raise ValueError("gamma must be finite and positive")
        self.t_gamma = float(t_gamma)
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def forward(
        self,
        nucleons: Mapping[str, torch.Tensor],
        clusters: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        density = interaction_density(nucleons["spacetime"], clusters, mask, self.alpha)
        # Avoid the singular derivative of 0**gamma when 0 < gamma < 1.
        nonzero = density > 0
        safe_density = torch.where(nonzero, density, 1)
        density_power = torch.where(nonzero, safe_density.pow(self.gamma), 0)
        particle_energy = self.t_gamma / (self.gamma + 1) ** 2.5 * density_power
        safe_ids = torch.where(mask & (clusters >= 0), clusters, 0)
        return torch.zeros_like(particle_energy).scatter_add(
            1, safe_ids, particle_energy
        )
