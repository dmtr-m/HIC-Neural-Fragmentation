"""Extract one table-allowed isotope per parent cluster and retain free nucleons."""

import csv
from pathlib import Path
from typing import Sequence

import torch
from torch import nn

from physics.kinematics import on_shell_four_momenta
from physics.lorentz_boost import lorentz_boost


def _load_isotopes(path: str | Path) -> tuple[tuple[int, int], ...]:
    """Read unique (N,Z) compositions; the caller supplies the stability table."""
    isotopes = set()
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"N", "Z", "A"}.issubset(reader.fieldnames or []):
            raise ValueError("isotope CSV must contain N, Z, and A columns")
        for row in reader:
            try:
                n, z, a = (int(row[name]) for name in ("N", "Z", "A"))
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"isotope CSV line {reader.line_num}: N, Z, A must be integers"
                ) from error
            if n < 0 or z < 0 or a <= 0 or a != n + z:
                raise ValueError(
                    f"isotope CSV line {reader.line_num}: require N,Z >= 0 and A=N+Z > 0"
                )
            if (n, z) in isotopes:
                raise ValueError(f"duplicate isotope composition (N={n}, Z={z})")
            isotopes.add((n, z))
    if not isotopes:
        raise ValueError("isotope CSV must contain at least one isotope")
    return tuple(sorted(isotopes, key=lambda nz: (-sum(nz), nz[1], nz[0])))


class StableIsotopeFilter(nn.Module):
    """Keep the largest feasible table isotope in each original cluster.

    Call filter(events, clusters, mask=None) after either MST baseline. Read
    the caller's CSV (N,Z,A columns; other columns ignored) once at construction.
    For a parent with N neutrons and Z protons, consider only table entries
    with no more of either species, and maximize A. Keep the required nearest
    protons and neutrons; all removed particles become separate singletons.
    Parents never exchange particles, and leftovers are not reclustered. If
    no isotope is feasible, return all parent particles as singletons. An
    already allowed composition keeps its entire membership.

    Distances are measured from the original parent's fixed geometric center
    in its COM frame. Reconstruct on-shell energies from momenta and explicit
    positive masses. Boost centered (0,x-mean(x)) offsets with that parent's
    velocity, discard transformed times, and do not propagate or recenter
    after removal. This is the same frozen snapshot convention as the reward
    wrapper; centering before the linear boost reduces origin cancellation.
    Among candidates with the same maximal A, minimize the sum of retained
    squared radii. Exact isotope ties prefer lower Z, then N. Equal-radius
    nucleons follow input order. Table membership is a composition criterion;
    no binding-energy acceptance test is applied.

    Inputs match RewardWrapper: float32/float64 events (B,N,F), int64 parent
    clusters (B,N), optional bool mask (B,N), and eight distinct nonnegative
    feature indices. Charge must be exactly 1 for protons or 0 for neutrons.
    Active momenta, positions, masses and charges must be finite. Other fields
    including source energy are ignored. Only mask & (clusters >= 0) is active;
    masked/unassigned NaNs and arbitrary parent ID gaps are supported.

    Returns a new (B,N) int64 partition on the input device, with contiguous
    event-local IDs ordered by first occurrence, and -1 for inactive rows.
    All active nucleons remain assigned, preserving particle and charge counts.
    Inputs are unchanged. This discrete postprocessor runs on CPU in float64,
    without autograd. The table path is explicit; there is no bundled default.
    """

    def __init__(
        self,
        isotope_csv: str | Path,
        *,
        momentum_indices: Sequence[int],
        position_indices: Sequence[int],
        mass_index: int,
        charge_index: int,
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
        self.momentum_indices = tuple(momentum_indices)
        self.position_indices = tuple(position_indices)
        self.mass_index = mass_index
        self.charge_index = charge_index
        self._indices = indices
        self.isotopes = _load_isotopes(isotope_csv)

    def _select_core(self, particles: torch.Tensor) -> torch.Tensor:
        protons = torch.where(particles[:, 7] == 1)[0]
        neutrons = torch.where(particles[:, 7] == 0)[0]
        feasible = [
            (n, z) for n, z in self.isotopes if n <= len(neutrons) and z <= len(protons)
        ]
        if not feasible:
            return torch.empty(0, dtype=torch.int64)
        largest_a = sum(feasible[0])
        if largest_a == len(particles):
            return torch.arange(len(particles))
        if largest_a == 1:
            # Every output particle is a singleton, regardless of core choice.
            return torch.empty(0, dtype=torch.int64)

        momenta = on_shell_four_momenta(
            particles[:, :3],
            particles[:, 6],
            torch.ones(len(particles), dtype=torch.bool),
        )
        total = momenta.sum(dim=0)
        if not torch.isfinite(total).all():
            raise ValueError("parent on-shell four-momentum must be finite")
        beta = total[1:] / total[0]
        if not torch.isfinite(beta).all() or beta.square().sum() >= 1:
            raise ValueError("parent rest-frame velocity must be finite and subluminal")
        offsets = particles[:, 3:6] - particles[:, 3:6].mean(dim=0)
        spacetime = torch.cat((torch.zeros_like(offsets[:, :1]), offsets), dim=1)
        radii_squared = lorentz_boost(spacetime, beta)[:, 1:].square().sum(dim=1)
        if not torch.isfinite(radii_squared).all():
            raise ValueError("parent rest-frame squared radii must be finite")
        protons = protons[torch.argsort(radii_squared[protons], stable=True)]
        neutrons = neutrons[torch.argsort(radii_squared[neutrons], stable=True)]

        def compactness(nz):
            n, z = nz
            cost = radii_squared[neutrons[:n]].sum() + radii_squared[protons[:z]].sum()
            return float(cost), z, n

        n, z = min((nz for nz in feasible if sum(nz) == largest_a), key=compactness)
        return torch.cat((protons[:z], neutrons[:n]))

    @torch.no_grad()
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
        if events.shape[-1] <= max(self._indices):
            raise ValueError("configured feature index is outside events.shape[-1]")
        if clusters.shape != events.shape[:2] or clusters.dtype != torch.int64:
            raise ValueError("clusters must be int64 with shape (B, N) matching events")
        if mask is None:
            mask = torch.ones(events.shape[:2], dtype=torch.bool, device=events.device)
        if mask.shape != events.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("mask must be bool with shape (B, N) matching events")
        if clusters.device != events.device or mask.device != events.device:
            raise ValueError("events, clusters, and mask must share a device")

        features = events[..., list(self._indices)].to(
            device="cpu", dtype=torch.float64
        )
        parents = clusters.cpu()
        active = mask.cpu() & (parents >= 0)
        if not torch.isfinite(features[active]).all():
            raise ValueError(
                "active momenta, positions, masses, and charges must be finite"
            )
        if (features[..., 6][active] <= 0).any():
            raise ValueError("active masses must be positive")
        charge = features[..., 7][active]
        if ((charge != 0) & (charge != 1)).any():
            raise ValueError("active charges must be 0 (neutron) or 1 (proton)")

        labels = torch.full(events.shape[:2], -1, dtype=torch.int64)
        for row in range(events.shape[0]):
            indices = torch.where(active[row])[0]
            labels[row, indices] = indices  # Start with a singleton for every nucleon.
            for parent in torch.unique(parents[row, indices]):
                members = indices[parents[row, indices] == parent]
                core = members[self._select_core(features[row, members])]
                if len(core):
                    labels[row, core] = core.min()
            # Each group's temporary ID is its first member's particle index.
            # Sorting those IDs therefore preserves first-occurrence ordering.
            _, compact = torch.unique(
                labels[row, indices], sorted=True, return_inverse=True
            )
            labels[row, indices] = compact
        return labels.to(events.device)
