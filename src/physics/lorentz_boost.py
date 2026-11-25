import torch
import torch.nn as nn


def lorentz_boost(four_vectors: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Observe four-vectors from a frame moving with velocity ``beta`` (c = 1).

    ``four_vectors`` has shape (..., 4), ordered as (E, px, py, pz) for momenta
    or (t, x, y, z) for spacetime points. ``beta`` has shape (..., 3); leading
    dimensions must broadcast. For (B, N, 4) particles, use (B, 1, 3) for one
    velocity per event, or (B, N, 3) for one per particle.

    Both inputs must be floating point tensors on the same device. Velocities
    must be finite with |beta| < 1; values are not checked to avoid device
    synchronization in repeated batched evaluations. The inverse uses -beta.

    Spacetime outputs describe the same events: equal input times generally
    become unequal output times. Synchronizing positions is a separate step.
    """
    if four_vectors.ndim == 0 or four_vectors.shape[-1] != 4:
        raise ValueError("four_vectors must have shape (..., 4)")
    if beta.ndim == 0 or beta.shape[-1] != 3:
        raise ValueError("beta must have shape (..., 3)")
    if not four_vectors.is_floating_point() or not beta.is_floating_point():
        raise TypeError("four_vectors and beta must be floating point tensors")

    time = four_vectors[..., :1]
    space = four_vectors[..., 1:]
    beta_squared = beta.square().sum(dim=-1, keepdim=True)
    gamma = torch.rsqrt(1 - beta_squared)
    beta_dot_space = (beta * space).sum(dim=-1, keepdim=True)

    boosted_time = gamma * (time - beta_dot_space)
    # (gamma - 1) / beta**2 = gamma**2 / (gamma + 1), regular at beta = 0.
    coefficient = gamma.square() / (gamma + 1)
    boosted_space = space + (coefficient * beta_dot_space - gamma * time) * beta
    return torch.cat((boosted_time, boosted_space), dim=-1)


class LorentzBoost(nn.Module):
    """Parameter-free module wrapping :func:`lorentz_boost`."""

    def forward(self, four_vectors: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        return lorentz_boost(four_vectors, beta)


def boost_phase_space(
    momenta: torch.Tensor, positions: torch.Tensor, beta: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Boost momenta and a common-time position snapshot with the same beta.

    ``momenta`` has shape (..., 4), ordered as (E, px, py, pz), and ``positions``
    has shape (..., 3) with identical leading dimensions. The snapshot defines
    the input time origin t = 0; time and length units must be consistent with
    c = 1. ``beta`` follows the broadcasting convention of :func:`lorentz_boost`.

    Return boosted momenta (..., 4) and spacetime points (..., 4), ordered as
    (t*, x*, y*, z*). The latter are generally not simultaneous. No propagation
    or shift of the spatial origin is applied.
    """
    if momenta.ndim == 0 or momenta.shape[-1] != 4:
        raise ValueError("momenta must have shape (..., 4)")
    if positions.shape != (*momenta.shape[:-1], 3):
        raise ValueError("positions must have shape (..., 3) matching momenta")
    if not momenta.is_floating_point() or not positions.is_floating_point():
        raise TypeError("momenta and positions must be floating point tensors")
    if beta.ndim == 0 or beta.shape[-1] != 3:
        raise ValueError("beta must have shape (..., 3)")

    spacetime = torch.cat((torch.zeros_like(positions[..., :1]), positions), dim=-1)
    # An extra vector axis shares gamma and the velocity between both fields.
    vectors = torch.stack((momenta, spacetime), dim=-2)
    boosted = lorentz_boost(vectors, beta.unsqueeze(-2))
    return boosted[..., 0, :], boosted[..., 1, :]
