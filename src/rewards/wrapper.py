"""Event rewards from configured particle features and hard cluster assignments."""

import math
from typing import Mapping, Sequence

import torch
from torch import nn

from physics.cluster_frame import prepare_cluster_rest_frame
from rewards.base import BaseReward
from rewards.weizsaecker import WeizsaeckerEnergyReward


class RewardWrapper(nn.Module):
    """Return one reward per event for maximization, with shape (B,).

    R = -sum_C(E_C + regularization_coefficient * W_C), where E_C is the
    sum of the supplied physical energy terms and W_C = -B_Weizsaecker(A_C,Z_C).
    Thus lower physical energies and, for positive regularization coefficient,
    larger reference binding energies yield higher rewards. The SACA fragment
    energy per nucleon is E_C/A_C; its event objective sums A_C*(E_C/A_C).
    There is no additional pair-counting factor or division by fragment size.

    Inputs are events (B, N, F), clusters (B, N) int64, and an optional boolean
    mask (B, N). Configure the three momentum columns in (px,py,pz) order,
    three position columns in (x,y,z) order, and scalar mass/charge columns.
    All eight indices must be distinct and nonnegative. Other columns,
    including stored transport energy, are ignored. Momentum, mass and energy
    coefficients must share energy units; positions and potential ranges must
    share length units, with c=1. Active masses must be positive and charges
    must be fixed proton/neutron labels 1/0. Physical values are caller
    responsibilities, as in the individual terms. Use float32 or float64.

    Cluster IDs are event-local in [0,N), with gaps allowed; negative IDs
    exclude particles. With a mask, only mask & (clusters >= 0) participates.
    Without a mask, all nonnegative IDs participate, so padding must have
    negative IDs. All input tensors must share a device.

    Preparation reconstructs on-shell energies and boosts once per partition.
    Boosted spatial coordinates are treated as a frozen, simultaneous snapshot:
    transformed times are discarded and replaced by the assumed common t*=0.
    No propagation is applied. This is the agreed snapshot approximation.

    Each supplied energy term must follow BaseReward and return raw fragment
    totals (B,N). Supply only physical energy terms in energy_terms; the
    Weizsaecker reference supplies fragment totals and is passed separately
    and weighted once. A zero regularization coefficient skips it.
    """

    def __init__(
        self,
        *,
        momentum_indices: Sequence[int],
        position_indices: Sequence[int],
        mass_index: int,
        charge_index: int,
        energy_terms: Mapping[str, BaseReward],
        weizsaecker: WeizsaeckerEnergyReward,
        regularization_coefficient: float,
    ) -> None:
        super().__init__()
        if len(momentum_indices) != 3 or len(position_indices) != 3:
            raise ValueError(
                "momentum_indices and position_indices must each contain 3 indices"
            )
        indices = (*momentum_indices, *position_indices, mass_index, charge_index)
        if any(
            not isinstance(index, int) or isinstance(index, bool) for index in indices
        ):
            raise TypeError("feature indices must be integers")
        if any(index < 0 for index in indices) or len(set(indices)) != 8:
            raise ValueError("feature indices must be distinct and nonnegative")
        if not energy_terms:
            raise ValueError("energy_terms must not be empty")
        if any(not isinstance(term, BaseReward) for term in energy_terms.values()):
            raise TypeError("energy_terms must contain BaseReward modules")
        if any(
            isinstance(term, WeizsaeckerEnergyReward) for term in energy_terms.values()
        ):
            raise ValueError(
                "pass the Weizsaecker reference separately from energy_terms"
            )
        if not isinstance(weizsaecker, WeizsaeckerEnergyReward):
            raise TypeError("weizsaecker must be a WeizsaeckerEnergyReward")
        if (
            not math.isfinite(regularization_coefficient)
            or regularization_coefficient < 0
        ):
            raise ValueError(
                "regularization_coefficient must be finite and nonnegative"
            )

        self.momentum_indices = tuple(momentum_indices)
        self.position_indices = tuple(position_indices)
        self.mass_index = mass_index
        self.charge_index = charge_index
        self._max_feature_index = max(indices)
        self.energy_terms = nn.ModuleDict(energy_terms)
        self.weizsaecker = weizsaecker
        self.regularization_coefficient = float(regularization_coefficient)

    def forward(
        self,
        events: torch.Tensor,
        clusters: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if events.ndim != 3:
            raise ValueError("events must have shape (B, N, F)")
        if events.dtype not in (torch.float32, torch.float64):
            raise TypeError("events must use float32 or float64")
        if events.shape[-1] <= self._max_feature_index:
            raise ValueError("configured feature index is outside events.shape[-1]")
        if clusters.shape != events.shape[:2]:
            raise ValueError("clusters must have shape (B, N) matching events")
        if clusters.dtype != torch.int64:
            raise TypeError("clusters must be int64")
        if mask is None:
            mask = torch.ones_like(clusters, dtype=torch.bool)
        if mask.shape != clusters.shape or mask.dtype != torch.bool:
            raise ValueError("mask must be bool with shape (B, N) matching events")
        if clusters.device != events.device or mask.device != events.device:
            raise ValueError("events, clusters, and mask must share a device")

        mass = events[..., self.mass_index]
        p4, x4 = prepare_cluster_rest_frame(
            events[..., list(self.momentum_indices)],
            events[..., list(self.position_indices)],
            mass,
            clusters,
            mask,
        )
        # Label the frozen boosted positions with the assumed common time.
        snapshot = torch.cat((torch.zeros_like(x4[..., :1]), x4[..., 1:]), dim=-1)
        nucleons = {
            "momenta": p4,
            "spacetime": snapshot,
            "mass": mass,
            "charge": events[..., self.charge_index],
        }
        total = events.new_zeros(events.shape[:2])
        for term in self.energy_terms.values():
            total = total + term(nucleons, clusters, mask)

        if self.regularization_coefficient != 0:
            reference = self.weizsaecker(nucleons, clusters, mask)
            total = total + self.regularization_coefficient * reference
        return -total.sum(dim=1)
