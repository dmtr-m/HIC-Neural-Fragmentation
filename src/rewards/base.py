"""Common interface for reward terms evaluated in fragment rest frames."""

from abc import ABC, abstractmethod
from typing import Mapping

import torch
import torch.nn as nn


class BaseReward(nn.Module, ABC):
    """Evaluate a partition using nucleons already in their cluster rest frames.

    Call physics.cluster_frame.prepare_cluster_rest_frame once before evaluating
    reward terms to construct on-shell energies from spatial momenta and explicit
    masses, then boost to fragment frames. Reuse its outputs across terms so
    kinetic and potential rewards share the same explicit transformation. This
    class does not perform another boost.

    ``nucleons`` is a mapping of named tensors in original particle order:
      "momenta":   (B, N, 4), ordered as (E*, px*, py*, pz*);
      "spacetime": (B, N, 4), ordered as (t*, x*, y*, z*).
    Concrete rewards may require additional intrinsic fields, such as "mass"
    or "charge", with one value per nucleon. Energy, mass, length, and time
    units must be consistent with c = 1.

    ``clusters`` is (B, N) int64, with event-local cluster IDs in [0, N).
    ``mask`` is (B, N) bool, True for real particles. Only particles satisfying
    mask & (clusters >= 0) participate; -1 marks unassigned particles. Reward
    implementations must ignore inactive particles in all reductions and pairs.

    Coordinate times are the exact boosted event times. An instantaneous
    potential additionally requires a common-time prescription in that frame.
    """

    @abstractmethod
    def forward(
        self,
        nucleons: Mapping[str, torch.Tensor],
        clusters: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return (B, N) values indexed by cluster ID, with empty slots zero.

        Concrete terms define their formula, sign, and normalization. Combining
        terms and reducing fragment values into a split score belong to the
        caller. Implementations should preserve autograd through nucleon data;
        the cluster assignments themselves are discrete.
        """
        raise NotImplementedError
