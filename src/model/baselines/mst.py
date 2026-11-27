"""MST fragments using spatial or momentum distances in each pair's rest frame."""

import math
from typing import Sequence

import numpy as np
import torch
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from torch import nn

from physics.kinematics import on_shell_four_momenta
from physics.lorentz_boost import lorentz_boost


class SpatialMST(nn.Module):
    """Connect nucleons whose pair-rest-frame separation is <= distance_threshold.

    Each pair uses beta_ij = (p_i + p_j)/(E_i + E_j), with on-shell energies
    reconstructed from spatial momenta and explicit positive masses. Positions
    describe a simultaneous input snapshot at t=0. Boost the separation
    (0, x_i-x_j) into that pair's rest frame and use its spatial norm, discarding
    transformed times without propagation, as in RewardWrapper's frozen
    snapshot convention. Boosting the difference is equivalent to boosting
    both coordinates and subtracting, and avoids cancellation from the origin.

    Fragments are connected components of these links, equivalently obtained
    by cutting a minimum spanning tree at distance_threshold. Linked chains
    belong to one fragment even if their endpoints exceed the cutoff. There
    is no momentum-distance cut, binding-energy test, or (A,Z) stability filter.
    Momenta enter only through the coordinate boosts. Singletons are retained.

    Inputs match RewardWrapper: events (B,N,F), optional bool mask (B,N), and
    configurable distinct nonnegative momentum, position and mass indices.
    Momentum and mass share energy units; the cutoff shares position units
    (e.g. GeV and fm, c=1). Other columns, including stored energy and charge,
    are ignored. Active inputs must be finite, with positive masses.

    Returns (B,N) int64 labels on the input device. IDs are contiguous from
    zero in each event, in order of first occurrence; padding is -1. Without
    a mask every particle participates. This discrete baseline runs on CPU
    in float64 using SciPy neighbor search, with no autograd. At input t=0,
    boosted spatial distances cannot shrink, so an input-frame radius search
    is an exact candidate filter before the pairwise boosts.
    """

    def __init__(
        self,
        *,
        distance_threshold: float,
        momentum_indices: Sequence[int],
        position_indices: Sequence[int],
        mass_index: int,
    ) -> None:
        super().__init__()
        if not math.isfinite(distance_threshold) or distance_threshold <= 0:
            raise ValueError("distance_threshold must be finite and positive")
        if len(momentum_indices) != 3 or len(position_indices) != 3:
            raise ValueError(
                "momentum_indices and position_indices must each contain 3 indices"
            )
        indices = (*momentum_indices, *position_indices, mass_index)
        if any(
            not isinstance(index, int) or isinstance(index, bool) for index in indices
        ):
            raise TypeError("feature indices must be integers")
        if any(index < 0 for index in indices) or len(set(indices)) != 7:
            raise ValueError("feature indices must be distinct and nonnegative")

        self.distance_threshold = float(distance_threshold)
        self.momentum_indices = tuple(momentum_indices)
        self.position_indices = tuple(position_indices)
        self.mass_index = mass_index
        self._indices = indices

    @torch.no_grad()
    def forward(
        self, events: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if events.ndim != 3:
            raise ValueError("events must have shape (B, N, F)")
        if events.dtype not in (torch.float32, torch.float64):
            raise TypeError("events must use float32 or float64")
        if events.shape[-1] <= max(self._indices):
            raise ValueError("configured feature index is outside events.shape[-1]")
        if mask is None:
            mask = torch.ones(events.shape[:2], dtype=torch.bool, device=events.device)
        if mask.shape != events.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("mask must be bool with shape (B, N) matching events")
        if mask.device != events.device:
            raise ValueError("events and mask must share a device")

        features = events[..., list(self._indices)].to(
            device="cpu", dtype=torch.float64
        )
        active = mask.cpu()
        if not torch.isfinite(features[active]).all():
            raise ValueError("active momenta, positions, and masses must be finite")
        if (features[..., 6][active] <= 0).any():
            raise ValueError("active masses must be positive")

        clusters = torch.full(events.shape[:2], -1, dtype=torch.int64)
        for row in range(events.shape[0]):
            particles = features[row, active[row]]
            n = len(particles)
            if n == 0:
                continue
            positions = particles[:, 3:6]
            pairs = cKDTree(positions.numpy()).query_pairs(
                self.distance_threshold, output_type="ndarray"
            )
            if len(pairs):
                momenta = on_shell_four_momenta(
                    particles[:, :3], particles[:, 6], torch.ones(n, dtype=torch.bool)
                )
                if not torch.isfinite(momenta).all():
                    raise ValueError("reconstructed on-shell energies must be finite")
                pair_momenta = momenta[pairs].sum(dim=1)
                beta = pair_momenta[:, 1:] / pair_momenta[:, :1]
                if not torch.isfinite(beta).all() or (beta.square().sum(-1) >= 1).any():
                    raise ValueError(
                        "pair rest-frame velocities must be finite and subluminal"
                    )
                separation = positions[pairs[:, 0]] - positions[pairs[:, 1]]
                displacement = torch.cat(
                    (torch.zeros_like(separation[:, :1]), separation), dim=1
                )
                boosted = lorentz_boost(displacement, beta)
                distances = torch.linalg.vector_norm(boosted[:, 1:], dim=1)
                pairs = pairs[(distances <= self.distance_threshold).numpy()]

            graph = csr_array(
                (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)
            )
            _, labels = connected_components(graph, directed=False)
            clusters[row, active[row]] = torch.from_numpy(labels).to(torch.int64)
        return clusters.to(events.device)


class MomentumMST(nn.Module):
    """Connect pairs whose COM-frame momentum difference is <= momentum_threshold.

    Reconstruct on-shell four-momenta using explicit positive masses, then
    boost each pair's four-momentum difference with
    beta_ij = (p_i + p_j)/(E_i + E_j). Its spatial norm is |p_i* - p_j*| = 2k*,
    where k* is either particle's momentum magnitude in that pair's COM frame,
    including for unequal masses. The cutoff is on the full difference, not k*.

    Fragments are connected components, equivalently a thresholded minimum
    spanning tree. Chains connect transitively and singletons are retained.
    Positions, charge and stored source energy are ignored: spatially distant
    particles can join. There is no spatial, binding-energy or stability cut.

    Inputs are float32/float64 events (B,N,F) and an optional bool mask (B,N).
    Configure three distinct momentum indices and a separate mass index.
    Momenta, masses and momentum_threshold use the same energy units (c=1).
    Active momenta and masses must be finite, and masses must be positive.
    Masked rows may contain NaNs. Without a mask every row participates.

    Returns (B,N) int64 event-local labels on the input device, contiguous in
    order of first occurrence, with -1 for padding. Computation runs on CPU
    in float64 without autograd. All unordered pairs are tested: a radius
    search on input-frame momenta is not a safe candidate filter, because a
    boost can reduce their difference. Time and pair storage scale as O(N^2)
    per event.
    """

    def __init__(
        self,
        *,
        momentum_threshold: float,
        momentum_indices: Sequence[int],
        mass_index: int,
    ) -> None:
        super().__init__()
        if not math.isfinite(momentum_threshold) or momentum_threshold <= 0:
            raise ValueError("momentum_threshold must be finite and positive")
        if len(momentum_indices) != 3:
            raise ValueError("momentum_indices must contain 3 indices")
        indices = (*momentum_indices, mass_index)
        if any(
            not isinstance(index, int) or isinstance(index, bool) for index in indices
        ):
            raise TypeError("feature indices must be integers")
        if any(index < 0 for index in indices) or len(set(indices)) != 4:
            raise ValueError("feature indices must be distinct and nonnegative")

        self.momentum_threshold = float(momentum_threshold)
        self.momentum_indices = tuple(momentum_indices)
        self.mass_index = mass_index
        self._indices = indices

    @torch.no_grad()
    def forward(
        self, events: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if events.ndim != 3:
            raise ValueError("events must have shape (B, N, F)")
        if events.dtype not in (torch.float32, torch.float64):
            raise TypeError("events must use float32 or float64")
        if events.shape[-1] <= max(self._indices):
            raise ValueError("configured feature index is outside events.shape[-1]")
        if mask is None:
            mask = torch.ones(events.shape[:2], dtype=torch.bool, device=events.device)
        if mask.shape != events.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("mask must be bool with shape (B, N) matching events")
        if mask.device != events.device:
            raise ValueError("events and mask must share a device")

        features = events[..., list(self._indices)].to(
            device="cpu", dtype=torch.float64
        )
        active = mask.cpu()
        if not torch.isfinite(features[active]).all():
            raise ValueError("active momenta and masses must be finite")
        if (features[..., 3][active] <= 0).any():
            raise ValueError("active masses must be positive")

        clusters = torch.full(events.shape[:2], -1, dtype=torch.int64)
        for row in range(events.shape[0]):
            particles = features[row, active[row]]
            n = len(particles)
            if n == 0:
                continue
            pairs = np.column_stack(np.triu_indices(n, k=1))
            if len(pairs):
                momenta = on_shell_four_momenta(
                    particles[:, :3], particles[:, 3], torch.ones(n, dtype=torch.bool)
                )
                if not torch.isfinite(momenta).all():
                    raise ValueError("reconstructed on-shell energies must be finite")
                pair_momenta = momenta[pairs].sum(dim=1)
                beta = pair_momenta[:, 1:] / pair_momenta[:, :1]
                if not torch.isfinite(beta).all() or (beta.square().sum(-1) >= 1).any():
                    raise ValueError(
                        "pair rest-frame velocities must be finite and subluminal"
                    )
                difference = momenta[pairs[:, 0]] - momenta[pairs[:, 1]]
                boosted = lorentz_boost(difference, beta)
                distances = torch.linalg.vector_norm(boosted[:, 1:], dim=1)
                if not torch.isfinite(distances).all():
                    raise ValueError("pair momentum distances must be finite")
                pairs = pairs[(distances <= self.momentum_threshold).numpy()]

            graph = csr_array(
                (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)
            )
            _, labels = connected_components(graph, directed=False)
            clusters[row, active[row]] = torch.from_numpy(labels).to(torch.int64)
        return clusters.to(events.device)
