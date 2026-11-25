"""Bare Yukawa potential from Eq. (3.13) of arXiv:nucl-th/9803035."""

import math
from typing import Mapping

import torch

from rewards.base import BaseReward


class YukawaEnergyReward(BaseReward):
    """Sum v0 * exp(-r_ij / gamma_y) / r_ij within each fragment.

    Reads "spacetime" (B, N, 4), ordered as (t*, x*, y*, z*). Positions must
    first be synchronized to a common time in each cluster's rest frame by
    the caller. The interaction applies to all nucleon pairs, including neutrons.

    ``v0`` has units of energy times length; a negative value is attractive.
    ``gamma_y`` is a positive range in the same length units as the coordinates.
    This is the bare potential (3.13), with no Gaussian folding or cutoff:
    distinct particles at the same position have singular energy for v0 != 0.
    Setting v0 = 0 disables the interaction.

    Returns raw totals (B, N) indexed by cluster ID. Each distinct pair is
    counted once; inactive particles and unused cluster slots contribute zero.
    """

    def __init__(self, v0: float, gamma_y: float) -> None:
        super().__init__()
        if not math.isfinite(v0):
            raise ValueError("v0 must be finite")
        if not math.isfinite(gamma_y) or gamma_y <= 0:
            raise ValueError("gamma_y must be finite and positive")
        self.v0 = float(v0)
        self.gamma_y = float(gamma_y)

    def forward(
        self,
        nucleons: Mapping[str, torch.Tensor],
        clusters: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        spacetime = nucleons["spacetime"]
        if spacetime.ndim != 3 or spacetime.shape[-1] != 4:
            raise ValueError('nucleons["spacetime"] must have shape (B, N, 4)')
        if clusters.shape != spacetime.shape[:2] or mask.shape != spacetime.shape[:2]:
            raise ValueError("clusters and mask must have shape (B, N)")
        if not spacetime.is_floating_point():
            raise TypeError("spacetime must be a floating point tensor")
        if clusters.dtype != torch.int64 or mask.dtype != torch.bool:
            raise TypeError("clusters must be int64 and mask must be bool")

        active = mask & (clusters >= 0)
        positions = torch.where(active.unsqueeze(-1), spacetime[..., 1:], 0)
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
            & (self.v0 != 0)
        )
        displacement = positions.unsqueeze(2) - positions.unsqueeze(1)
        distance_squared = displacement.square().sum(dim=-1)
        # Keep self-pairs and excluded pairs away from the 1/r singularity.
        distance = torch.sqrt(torch.where(pairs, distance_squared, 1))
        pair_energy = torch.where(
            pairs, self.v0 * torch.exp(-distance / self.gamma_y) / distance, 0
        )
        particle_energy = pair_energy.sum(dim=-1)
        return torch.zeros_like(particle_energy).scatter_add(
            1, safe_ids, particle_energy
        )
