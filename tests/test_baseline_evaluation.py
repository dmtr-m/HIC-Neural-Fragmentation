"""Dataset batching through pairwise-boosted MST to analytic event scores."""

import polars as pl
import pytest
import torch
from torch.utils.data import DataLoader

from dataset.collate import collate_events
from dataset.dataset import EventsDataset
from model.baselines import MomentumMST, SpatialMST, evaluate_baseline
from rewards.coulomb import CoulombEnergyReward
from rewards.kinetic_energy import KineticEnergyReward
from rewards.weizsaecker import WeizsaeckerEnergyReward
from rewards.wrapper import RewardWrapper

PX, PY, PZ = "fParticles.fPx", "fParticles.fPy", "fParticles.fPz"
X, Y, Z = "fParticles.fX", "fParticles.fY", "fParticles.fZ"
MASS, PDG = "model_mass", "fParticles.fPdg"
COLUMNS = [PX, PY, PZ, X, Y, Z, MASS]
INDICES = dict(momentum_indices=(0, 1, 2), position_indices=(3, 4, 5), mass_index=6)


def make_loader(batch_size=2):
    # Event 0 has a stationary pp pair at d=2 plus an isolated neutron.
    # Event 1 has beta_z=0.6: input d_z=2 becomes d*=2.5 and is split.
    # The last three events include a moving singleton and an all-empty batch.
    counts = [3, 2, 0, 1, 0]
    frame = pl.DataFrame(
        {
            "fEventNr": [10, 20, 30, 40, 50],
            PX: [[0.0] * n for n in counts],
            PY: [[0.0] * n for n in counts],
            PZ: [[0.0] * 3, [0.75] * 2, [], [0.75], []],
            X: [[0.0, 2.0, 20.0], [0.0, 0.0], [], [0.0], []],
            Y: [[0.0] * n for n in counts],
            Z: [[0.0] * 3, [0.0, 2.0], [], [0.0], []],
            MASS: [[1.0] * n for n in counts],
            PDG: [[2212, 2212, 2112], [2212, 2212], [], [2112], []],
        }
    )
    dataset = EventsDataset(
        frame,
        particle_columns=COLUMNS,
        event_columns=["fEventNr"],
        pdg_features=["charge"],
    )
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_events
    )


def make_reward():
    return RewardWrapper(
        **INDICES,
        charge_index=7,
        energy_terms={
            "kinetic": KineticEnergyReward(),
            "coulomb": CoulombEnergyReward(e_squared=0.00144),
        },
        weizsaecker=WeizsaeckerEnergyReward(a_v=0, a_s=0, a_c=0, a_a=0, a_p=0),
        regularization_coefficient=0,
    )


@pytest.mark.parametrize("batch_size", [1, 2, 4])
@pytest.mark.parametrize("kind", ["spatial", "momentum"])
def test_runner_preserves_event_order_and_returns_analytic_rewards_and_counts(
    batch_size, kind
):
    if kind == "spatial":
        baseline = SpatialMST(distance_threshold=2.25, **INDICES)
        expected_fragments = [2, 2, 0, 1, 0]
        expected_rewards = [-0.00072, 0, 0, 0, 0]
    else:
        baseline = MomentumMST(
            momentum_threshold=0.1,
            momentum_indices=INDICES["momentum_indices"],
            mass_index=INDICES["mass_index"],
        )
        expected_fragments = [1, 1, 0, 1, 0]
        # All momenta match within each event. The distant neutron joins the
        # pp pair; the moving pp pair joins too, with boosted separation 2.5.
        expected_rewards = [-0.00072, -0.00144 / 2.5, 0, 0, 0]
    reward = make_reward()
    result = evaluate_baseline(make_loader(batch_size), baseline, reward)
    torch.testing.assert_close(
        result.events, torch.tensor([[10], [20], [30], [40], [50.0]])
    )
    torch.testing.assert_close(result.particle_counts, torch.tensor([3, 2, 0, 1, 0]))
    torch.testing.assert_close(result.fragment_counts, torch.tensor(expected_fragments))
    # Moving singletons have zero internal kinetic energy in their frames.
    # Allow 0.3 keV for float32 cancellation in boosted E* - m.
    torch.testing.assert_close(
        result.rewards, torch.tensor(expected_rewards), rtol=1e-5, atol=3e-7
    )
    assert not result.rewards.requires_grad
    assert result.rewards.device.type == result.events.device.type == "cpu"
    assert baseline.training and reward.training


def test_empty_loader_raises():
    with pytest.raises(ValueError, match="at least one batch"):
        evaluate_baseline(
            [], SpatialMST(distance_threshold=2.25, **INDICES), make_reward()
        )


def test_misaligned_event_metadata_is_rejected():
    batch = next(iter(make_loader()))
    batch["event"] = batch["event"][:1]
    with pytest.raises(ValueError, match="event metadata"):
        evaluate_baseline(
            [batch], SpatialMST(distance_threshold=2.25, **INDICES), make_reward()
        )
