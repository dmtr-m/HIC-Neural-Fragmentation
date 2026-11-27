"""Gaussian interaction density from Eq. (3.9) of arXiv:nucl-th/9803035."""

import math

import torch


def interaction_density(
    spacetime: torch.Tensor,
    clusters: torch.Tensor,
    mask: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Return rho_i = (alpha/pi)**(3/2) * sum_{j != i} exp(-alpha*r_ij**2).

    ``spacetime`` is (B, N, 4), ordered as (t*, x*, y*, z*). Positions must be
    at a common time in each fragment's rest frame. ``clusters`` and ``mask``
    follow cluster_frame conventions. Only active neighbors in the same
    fragment contribute; self-interactions are excluded. Inactive particles
    and isolated nucleons receive zero density.

    ``alpha`` has units of inverse length squared; output (B, N) has units of
    inverse volume. This is an interaction density, without division by a
    reference nuclear density. Pair calculations use O(B*N**2) storage.
    """
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    if spacetime.ndim != 3 or spacetime.shape[-1] != 4:
        raise ValueError("spacetime must have shape (B, N, 4)")
    if clusters.shape != spacetime.shape[:2] or mask.shape != spacetime.shape[:2]:
        raise ValueError("clusters and mask must have shape (B, N)")
    if not spacetime.is_floating_point():
        raise TypeError("spacetime must be a floating point tensor")
    if clusters.dtype != torch.int64 or mask.dtype != torch.bool:
        raise TypeError("clusters must be int64 and mask must be bool")

    active = mask & (clusters >= 0)
    positions = torch.where(active.unsqueeze(-1), spacetime[..., 1:], 0)
    off_diagonal = ~torch.eye(
        spacetime.shape[1], dtype=torch.bool, device=spacetime.device
    )
    pairs = (
        off_diagonal
        & active.unsqueeze(2)
        & active.unsqueeze(1)
        & (clusters.unsqueeze(2) == clusters.unsqueeze(1))
    )
    displacement = positions.unsqueeze(2) - positions.unsqueeze(1)
    distance_squared = displacement.square().sum(dim=-1)
    overlap = torch.where(pairs, torch.exp(-alpha * distance_squared), 0)
    return (alpha / math.pi) ** 1.5 * overlap.sum(dim=-1)
