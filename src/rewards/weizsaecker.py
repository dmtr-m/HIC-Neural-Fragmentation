"""Weizsaecker reference energy for fragment regularization."""

import math
from typing import Mapping

import torch

from rewards.base import BaseReward


class WeizsaeckerEnergyReward(BaseReward):
    """Return the reference internal energy -B(A, Z) for each fragment.

    B = a_v*A - a_s*A**(2/3) - a_c*Z*(Z-1)/A**(1/3)
        - a_a*(A-2*Z)**2/A + delta.
    Here delta = +a_p/sqrt(A) for even-even nuclei, -a_p/sqrt(A) for
    odd-odd nuclei, and zero for odd A. The five-term formula and this pairing
    variant are described in MIT 22.01, Spring 2024, Recitation 3, slide 12:
    https://ocw.mit.edu/courses/22-01-introduction-to-nuclear-engineering-and-ionizing-radiation-spring-2024/mit22_01_s24_rec3.pdf

    All coefficients are explicit, finite, nonnegative energies; zero disables
    a term. Supply them in the same energy units as the other reward terms.
    This is a composition-based reference, not an additional interaction to
    add to T + V. The caller defines any deviation penalty and its weight.

    Reads "charge" (B, N): fixed proton/neutron labels 1/0. Active entries must
    describe ordinary nucleons; these physical labels are caller
    responsibilities. All input tensors must share a device. "momenta"
    (B, N, 4) supplies the output shape and floating dtype only. Values do not
    depend on momenta or coordinates and have no gradients through those fields
    or the discrete composition.

    Returns totals (B, N) indexed by cluster ID. If per_nucleon=True, returns
    -B/A instead. Empty slots and single nucleons have zero reference energy.
    For A >= 2 the formula is used without clipping, including negative B;
    the liquid-drop approximation is not an accurate light-nucleus mass table.
    """

    def __init__(
        self,
        a_v: float,
        a_s: float,
        a_c: float,
        a_a: float,
        a_p: float,
        *,
        per_nucleon: bool = False,
    ) -> None:
        super().__init__()
        for name, value in (
            ("a_v", a_v),
            ("a_s", a_s),
            ("a_c", a_c),
            ("a_a", a_a),
            ("a_p", a_p),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            setattr(self, name, float(value))
        if not isinstance(per_nucleon, bool):
            raise TypeError("per_nucleon must be bool")
        self.per_nucleon = per_nucleon

    def forward(
        self,
        nucleons: Mapping[str, torch.Tensor],
        clusters: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        momenta = nucleons["momenta"]
        charge = nucleons["charge"]
        if momenta.ndim != 3 or momenta.shape[-1] != 4:
            raise ValueError('nucleons["momenta"] must have shape (B, N, 4)')
        shape = momenta.shape[:2]
        if charge.shape != shape or clusters.shape != shape or mask.shape != shape:
            raise ValueError("charge, clusters, and mask must have shape (B, N)")
        if not momenta.is_floating_point():
            raise TypeError("momenta must be a floating point tensor")
        if clusters.dtype != torch.int64 or mask.dtype != torch.bool:
            raise TypeError("clusters must be int64 and mask must be bool")

        active = mask & (clusters >= 0)
        safe_ids = torch.where(active, clusters, 0)
        # Count with integers for exact parity; select out NaNs before casting.
        safe_charge = torch.where(active, charge, 0).to(dtype=torch.int64)
        count = torch.zeros_like(clusters).scatter_add(1, safe_ids, active.long())
        protons = torch.zeros_like(clusters).scatter_add(1, safe_ids, safe_charge)

        # Dummy A=1 keeps powers and divisions finite in empty fragment slots.
        a = count.clamp_min(1).to(dtype=momenta.dtype)
        z = protons.to(dtype=momenta.dtype)
        radius = a.pow(1 / 3)
        pairing_sign = torch.where(count % 2 != 0, 0, 1 - 2 * (protons % 2))
        binding = (
            self.a_v * a
            - self.a_s * radius.square()
            - self.a_c * z * (z - 1) / radius
            - self.a_a * (a - 2 * z).square() / a
            + self.a_p * pairing_sign.to(dtype=momenta.dtype) / a.sqrt()
        )
        energy = -binding / a if self.per_nucleon else -binding
        return torch.where(count > 1, energy, 0)
