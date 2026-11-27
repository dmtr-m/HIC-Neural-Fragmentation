"""Evaluate MST partitions on existing dataset batches."""

from dataclasses import dataclass
from typing import Iterable, Mapping

import torch

from model.baselines.mst import MomentumMST, SpatialMST
from rewards.wrapper import RewardWrapper


@dataclass(frozen=True)
class BaselineEvaluation:
    """CPU tensors in loader order, with one row per event, including empty ones.

    ``events`` preserves the batch's event-level features (E,F_e); ``rewards``
    is (E,) with the configured wrapper's maximization sign and energy units.
    ``particle_counts`` and ``fragment_counts`` are (E,) int64. The latter
    includes isolated nucleons. An empty event has zero reward and counts.
    """

    events: torch.Tensor
    rewards: torch.Tensor
    particle_counts: torch.Tensor
    fragment_counts: torch.Tensor


@torch.no_grad()
def evaluate_baseline(
    batches: Iterable[Mapping[str, torch.Tensor]],
    baseline: SpatialMST | MomentumMST,
    reward: RewardWrapper,
) -> BaselineEvaluation:
    """Cluster and score batches from DataLoader(collate_fn=collate_events).

    Supply the configured baseline and RewardWrapper; no physical coefficients,
    feature indices, cuts, or threshold defaults are selected here. Batches need
    ``particles``, ``mask`` and ``event`` tensors in the existing dataset format.
    The caller places batches and reward modules on compatible devices. Module
    training modes are unchanged; gradients are disabled during evaluation.

    Event metadata and results are collected on CPU in iteration order, so use
    shuffle=False to preserve dataset order. Partitions can be inspected by
    calling the baseline directly. Raises ValueError if no batches are supplied.
    """
    events, rewards, particle_counts, fragment_counts = [], [], [], []
    for batch in batches:
        particles, mask = batch["particles"], batch["mask"]
        metadata = batch["event"]
        if metadata.ndim != 2 or metadata.shape[0] != particles.shape[0]:
            raise ValueError(
                "event metadata must have shape (B, F_e) matching particles"
            )
        clusters = baseline(particles, mask)
        scores = reward(particles, clusters, mask)
        counts = (
            clusters.max(dim=1).values + 1
            if clusters.shape[1]
            else torch.zeros(
                clusters.shape[0], dtype=torch.int64, device=clusters.device
            )
        )
        events.append(metadata.detach().cpu())
        rewards.append(scores.cpu())
        particle_counts.append(mask.sum(dim=1).cpu())
        fragment_counts.append(counts.cpu())

    if not rewards:
        raise ValueError("batches must contain at least one batch")
    return BaselineEvaluation(
        events=torch.cat(events),
        rewards=torch.cat(rewards),
        particle_counts=torch.cat(particle_counts),
        fragment_counts=torch.cat(fragment_counts),
    )
