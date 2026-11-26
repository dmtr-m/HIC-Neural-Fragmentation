"""Batched rest frames for hard, nonoverlapping fragment assignments."""

import torch

from physics.kinematics import on_shell_four_momenta
from physics.lorentz_boost import boost_phase_space


def cluster_beta(
    momenta: torch.Tensor, cluster_ids: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Gather each fragment's velocity to its nucleons, returning (B, N, 3).

    ``momenta`` is (B, N, 4), ordered as (E, px, py, pz). ``cluster_ids`` is
    (B, N) int64, with IDs local to each event and in [0, N). IDs may have gaps;
    -1 excludes a nucleon from evaluation. ``mask`` is (B, N) bool, True for
    real particles, as returned by collate_events. Masked particles are ignored
    regardless of their IDs or momenta and receive zero velocity.

    Each nonempty fragment must have future-directed timelike total momentum.
    As in lorentz_boost, physical values are not checked on the host. Scatter
    and gather use O(B*N) storage, including unused cluster slots, with no
    data-dependent output size or device synchronization.
    """
    if momenta.ndim != 3 or momenta.shape[-1] != 4:
        raise ValueError("momenta must have shape (B, N, 4)")
    if cluster_ids.shape != momenta.shape[:2] or mask.shape != momenta.shape[:2]:
        raise ValueError("cluster_ids and mask must have shape (B, N) matching momenta")
    if not momenta.is_floating_point():
        raise TypeError("momenta must be a floating point tensor")
    if cluster_ids.dtype != torch.int64 or mask.dtype != torch.bool:
        raise TypeError("cluster_ids must be int64 and mask must be bool")

    active = mask & (cluster_ids >= 0)
    safe_ids = torch.where(active, cluster_ids, 0)
    indices = safe_ids.unsqueeze(-1).expand_as(momenta)
    masked_momenta = torch.where(active.unsqueeze(-1), momenta, 0)
    totals = torch.zeros_like(momenta).scatter_add(1, indices, masked_momenta)
    particle_totals = totals.gather(1, indices)

    # Empty fragments have zero energy; protect division for padding as well.
    energy = particle_totals[..., :1]
    safe_energy = torch.where(energy != 0, energy, 1)
    beta = particle_totals[..., 1:] / safe_energy
    return torch.where(active.unsqueeze(-1), beta, 0)


def cluster_rest_frame(
    momenta: torch.Tensor,
    positions: torch.Tensor,
    cluster_ids: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Boost every fragment's momenta and positions to its own rest frame.

    Inputs retain the original particle order: momenta (B, N, 4), common-time
    positions (B, N, 3), cluster_ids (B, N), and padding mask (B, N). See
    :func:`cluster_beta` for membership conventions and :func:`boost_phase_space`
    for coordinates and units.

    Return momenta and spacetime points, both (B, N, 4). Inactive particles have
    zero output. Every active nucleon uses its fragment's velocity for both
    fields. Assignments are discrete; gradients flow through the momenta and
    positions, including the momentum dependence of each fragment's velocity.
    """
    beta = cluster_beta(momenta, cluster_ids, mask)
    if positions.shape != (*momenta.shape[:2], 3):
        raise ValueError("positions must have shape (B, N, 3) matching momenta")
    if not positions.is_floating_point():
        raise TypeError("positions must be a floating point tensor")

    active = (mask & (cluster_ids >= 0)).unsqueeze(-1)
    # Select rather than multiply: padding may contain NaNs or stale values.
    momenta = torch.where(active, momenta, 0)
    positions = torch.where(active, positions, 0)
    return boost_phase_space(momenta, positions, beta)


def prepare_cluster_rest_frame(
    spatial_momenta: torch.Tensor,
    positions: torch.Tensor,
    mass: torch.Tensor,
    cluster_ids: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare reward frames from momenta (B, N, 3) and explicit masses (B, N).

    Reconstruct E = sqrt(p**2 + m**2) before computing fragment velocities and
    boosting. Stored transport energy is not an input. Use the same masses
    when evaluating kinetic energy. Coordinates, membership, and return values
    follow :func:`cluster_rest_frame`, including its unequal output times.

    Padding and unassigned particles are excluded before reconstruction, so
    their NaNs cannot contaminate values or gradients. Active masses must be
    positive and use the same energy units and device as spatial momenta.
    """
    active = mask & (cluster_ids >= 0)
    momenta = on_shell_four_momenta(spatial_momenta, mass, active)
    return cluster_rest_frame(momenta, positions, cluster_ids, mask)
