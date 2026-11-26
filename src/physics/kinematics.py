"""On-shell kinematics for reward preparation."""

import torch


def on_shell_four_momenta(
    spatial_momenta: torch.Tensor,
    mass: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Construct (E, px, py, pz) with E = sqrt(p**2 + m**2), using c = 1.

    Inputs are (..., 3) momenta, matching (...) positive masses and a boolean
    mask. Momentum and mass must use the same energy unit and device. Masses
    are supplied explicitly; no model or particle-species defaults are chosen.
    Physical values are caller responsibilities, as in the boost functions.

    Masked rows have zero output and gradients, even with NaN inputs. Use this
    before calculating fragment velocities, so the boost and kinetic energy
    use the same on-shell four-momenta rather than unverified source energies.
    """
    if spatial_momenta.ndim == 0 or spatial_momenta.shape[-1] != 3:
        raise ValueError("spatial_momenta must have shape (..., 3)")
    if mass.shape != spatial_momenta.shape[:-1] or mask.shape != mass.shape:
        raise ValueError("mass and mask must match the particle dimensions")
    if not spatial_momenta.is_floating_point() or not mass.is_floating_point():
        raise TypeError("spatial_momenta and mass must be floating point tensors")
    if mask.dtype != torch.bool:
        raise TypeError("mask must be bool")

    momentum = torch.where(mask.unsqueeze(-1), spatial_momenta, 0)
    # A positive dummy mass keeps sqrt's derivative finite in excluded rows.
    safe_mass = torch.where(mask, mass, 1)
    energy = torch.sqrt(momentum.square().sum(dim=-1) + safe_mass.square())
    four_momenta = torch.cat((energy.unsqueeze(-1), momentum), dim=-1)
    return torch.where(mask.unsqueeze(-1), four_momenta, 0)
