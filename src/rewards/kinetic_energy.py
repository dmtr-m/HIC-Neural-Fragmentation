"""Internal kinetic energy evaluated from explicitly boosted nucleons."""

from typing import Mapping

import torch

from rewards.base import BaseReward


class KineticEnergyReward(BaseReward):
    """Return each fragment's total internal kinetic energy in units with c = 1.

    Reads "momenta" (B, N, 4), ordered as (E*, px*, py*, pz*), and "mass"
    (B, N) from ``nucleons``. Both must be floating point tensors in the same
    energy units. First call physics.cluster_frame.prepare_cluster_rest_frame
    with the same masses to reconstruct on-shell energies and boost momenta.

    Computes T_C = sum(E_i* - m_i) for active nucleons in cluster C. Returns
    raw totals (B, N) indexed by event-local cluster ID, with unused slots zero.
    Reward sign, weighting, and normalization are chosen by the caller.
    """

    def forward(
        self,
        nucleons: Mapping[str, torch.Tensor],
        clusters: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        momenta = nucleons["momenta"]
        mass = nucleons["mass"]
        if momenta.ndim != 3 or momenta.shape[-1] != 4:
            raise ValueError('nucleons["momenta"] must have shape (B, N, 4)')
        shape = momenta.shape[:2]
        if mass.shape != shape:
            raise ValueError('nucleons["mass"] must have shape (B, N) matching momenta')
        if clusters.shape != shape or mask.shape != shape:
            raise ValueError(
                "clusters and mask must have shape (B, N) matching momenta"
            )
        if not momenta.is_floating_point() or not mass.is_floating_point():
            raise TypeError("momenta and mass must be floating point tensors")
        if clusters.dtype != torch.int64 or mask.dtype != torch.bool:
            raise TypeError("clusters must be int64 and mask must be bool")

        active = mask & (clusters >= 0)
        safe_ids = torch.where(active, clusters, 0)
        kinetic_energy = torch.where(active, momenta[..., 0] - mass, 0)
        return torch.zeros_like(kinetic_energy).scatter_add(1, safe_ids, kinetic_energy)
