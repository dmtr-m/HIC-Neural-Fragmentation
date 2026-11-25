"""Bare Coulomb potential from Eq. (3.14) of arXiv:nucl-th/9803035."""

import math
from typing import Mapping

import torch

from rewards.base import BaseReward


class CoulombEnergyReward(BaseReward):
    """Sum e_squared * Z_i * Z_j / r_ij over distinct pairs in each fragment.

    Reads "spacetime" (B, N, 4), ordered as (t*, x*, y*, z*), and "charge"
    (B, N), in units of elementary charge. The caller must provide positions
    at a common time in each fragment's rest frame before evaluating this
    instantaneous potential. Charge labels are fixed particle properties.

    ``e_squared`` has units of energy times length: choose its value to match
    the coordinate and energy units used by the other rewards. This implements
    the bare pair potential (3.14), rather than the Gaussian average (3.22).
    Coincident charged particles have divergent energy; no cutoff is added.

    Returns raw totals (B, N) indexed by cluster ID. Each pair is counted once,
    and padding, unassigned particles, and unused cluster slots contribute zero.
    """

    def __init__(self, e_squared: float) -> None:
        super().__init__()
        if not math.isfinite(e_squared) or e_squared <= 0:
            raise ValueError("e_squared must be finite and positive")
        self.e_squared = float(e_squared)

    def forward(
        self,
        nucleons: Mapping[str, torch.Tensor],
        clusters: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        spacetime = nucleons["spacetime"]
        charge = nucleons["charge"]
        if spacetime.ndim != 3 or spacetime.shape[-1] != 4:
            raise ValueError('nucleons["spacetime"] must have shape (B, N, 4)')
        shape = spacetime.shape[:2]
        if charge.shape != shape or clusters.shape != shape or mask.shape != shape:
            raise ValueError("charge, clusters, and mask must have shape (B, N)")
        if not spacetime.is_floating_point():
            raise TypeError("spacetime must be a floating point tensor")
        if clusters.dtype != torch.int64 or mask.dtype != torch.bool:
            raise TypeError("clusters must be int64 and mask must be bool")

        active = mask & (clusters >= 0)
        positions = torch.where(active.unsqueeze(-1), spacetime[..., 1:], 0)
        charge = torch.where(active, charge.to(dtype=spacetime.dtype), 0)
        safe_ids = torch.where(active, clusters, 0)

        n_particles = spacetime.shape[1]
        upper_triangle = torch.ones(
            n_particles, n_particles, dtype=torch.bool, device=spacetime.device
        ).triu(diagonal=1)
        pairs = (
            upper_triangle
            & active.unsqueeze(2)
            & active.unsqueeze(1)
            & (clusters.unsqueeze(2) == clusters.unsqueeze(1))
            & (charge.unsqueeze(2) != 0)
            & (charge.unsqueeze(1) != 0)
        )
        displacement = positions.unsqueeze(2) - positions.unsqueeze(1)
        distance_squared = displacement.square().sum(dim=-1)
        # Excluded pairs must not divide by zero, including diagonal entries.
        safe_distance_squared = torch.where(pairs, distance_squared, 1)
        pair_energy = torch.where(
            pairs,
            self.e_squared
            * charge.unsqueeze(2)
            * charge.unsqueeze(1)
            * torch.rsqrt(safe_distance_squared),
            0,
        )
        particle_energy = pair_energy.sum(dim=-1)
        return torch.zeros_like(particle_energy).scatter_add(
            1, safe_ids, particle_energy
        )
