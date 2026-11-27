"""Exercise real Parquet loading and dataset batching through to event rewards."""

import math

import polars as pl
import pytest
import torch
from torch.utils.data import DataLoader

from dataset.collate import collate_events
from dataset.dataset import EventsDataset
from dataset.preprocess import load_events
from model.baselines import SpatialMST
from rewards.coulomb import CoulombEnergyReward
from rewards.kinetic_energy import KineticEnergyReward
from rewards.skyrme2 import Skyrme2EnergyReward
from rewards.skyrme3 import Skyrme3EnergyReward
from rewards.weizsaecker import WeizsaeckerEnergyReward
from rewards.wrapper import RewardWrapper
from rewards.yukawa import YukawaEnergyReward

PDG, STATUS = "fParticles.fPdg", "fParticles.fStatus"
PX, PY, PZ = "fParticles.fPx", "fParticles.fPy", "fParticles.fPz"
X, Y, Z, ENERGY = "fParticles.fX", "fParticles.fY", "fParticles.fZ", "fParticles.fE"
# Explicit caller-supplied model masses and a fixture-only alignment marker.
MASS, PARTICLE_ID = "model_mass", "particle_id"
PARTICLE_COLUMNS = [PZ, X, MASS, PY, Z, PX, Y, ENERGY, PARTICLE_ID]


def particle(particle_id, pdg, *, px=0.0, pz=0.2, x=0.0, status=0):
    return {
        PARTICLE_ID: particle_id,
        PDG: pdg,
        STATUS: status,
        PX: px,
        PY: 0.0,
        PZ: pz,
        X: x,
        Y: 0.0,
        Z: 0.0,
        MASS: 0.938,
        # Source energy must be ignored in favor of on-shell reconstruction.
        ENERGY: float("nan"),
    }


def moving_pair(ids, pdgs, momentum, separation, beta, origin=0.0):
    # An inverse longitudinal boost of a pair with opposite transverse momenta.
    # Positions remain simultaneous and their separation is unchanged.
    energy = math.sqrt(0.938**2 + momentum**2)
    pz = beta * energy / math.sqrt(1 - beta**2)
    return [
        particle(ids[0], pdgs[0], px=momentum, pz=pz, x=origin),
        particle(ids[1], pdgs[1], px=-momentum, pz=pz, x=origin + separation),
    ]


@pytest.fixture
def event_file(tmp_path):
    neutron_proton = moving_pair((101, 102), (2212, 2112), 0.1, 2.0, 0.6)
    two_protons = moving_pair((103, 104), (2212, 2212), 0.2, 4.0, 0.3, origin=10)
    events = [
        [
            neutron_proton[0],
            particle(901, 211),  # Removed by the nucleon PDG cut.
            two_protons[0],
            particle(902, 2112, status=1),  # Removed by the status cut.
            neutron_proton[1],
            particle(903, 2212, pz=-0.1),  # Removed by the momentum cut.
            two_protons[1],
            particle(105, 2212, px=0.1, pz=0.4, x=30),  # Moving singleton.
        ],
        [particle(904, 211), *moving_pair((201, 202), (2212, 2212), 0.15, 3.0, 0.4)],
        [particle(301, 2112, status=1), particle(302, 211)],  # Fully cut event.
        [],  # Originally empty event.
        [particle(501, 2212)],  # Outside the event-level cut.
        [particle(601, 2212)],  # At its excluded upper boundary.
    ]
    columns = [*PARTICLE_COLUMNS, PDG, STATUS]
    frame = pl.DataFrame(
        {
            "fEventNr": [10, 20, 30, 40, 50, 60],
            "fB": [1.0, 2.0, 3.0, 4.0, 6.0, 5.0],
            "fNpa": [len(event) for event in events],
            **{
                name: [[p[name] for p in event] for event in events] for name in columns
            },
        },
        schema_overrides={PDG: pl.List(pl.Int32), STATUS: pl.List(pl.Int32)},
    )
    path = tmp_path / "events.parquet"
    frame.write_parquet(path)
    return path


def pair_reward(momentum, separation, proton_count):
    """Independent two-body scalar reference; no production physics helpers.

    All coefficients match the illustrative test configuration below, in
    GeV/fm. This checks the implemented convention, not a calibrated nucleus.
    """
    rho = (0.25 / math.pi) ** 1.5 * math.exp(-0.25 * separation**2)
    physical = (
        2 * (math.sqrt(0.938**2 + momentum**2) - 0.938)
        + (0.00144 / separation if proton_count == 2 else 0)
        - 0.02 * math.exp(-separation / 1.4) / separation
        - rho
        + 4 / 2.46**2.5 * rho**1.46
    )
    pairing = (1 if proton_count % 2 == 0 else -1) * 0.011 / math.sqrt(2)
    binding = (
        0.032
        - 0.018 * 2 ** (2 / 3)
        - 0.00072 * proton_count * (proton_count - 1) / 2 ** (1 / 3)
        - 0.0235 * (2 - 2 * proton_count) ** 2 / 2
        + pairing
    )
    return -physical + 0.4 * binding


@pytest.mark.parametrize("preload", [False, True])
@pytest.mark.parametrize("reverse_columns", [False, True])
@pytest.mark.parametrize("use_mst", [False, True])
def test_parquet_dataset_clustering_and_reward(
    event_file, preload, reverse_columns, use_mst
):
    frame = load_events(str(event_file), event_wise_limits={"fB": (0, 5)})
    assert frame["fEventNr"].to_list() == [10, 20, 30, 40]
    particle_columns = PARTICLE_COLUMNS[::-1] if reverse_columns else PARTICLE_COLUMNS
    pdg_features = (
        ["baryon_number", "charge"] if reverse_columns else ["charge", "baryon_number"]
    )
    dataset = EventsDataset(
        frame,
        particle_columns=particle_columns,
        event_columns=["fEventNr", "fNpa", "fB"],
        pdg_features=pdg_features,
        particle_wise_limits={PDG: {2212, 2112}, STATUS: {0}, PZ: (0, None)},
        preload=preload,
    )
    feature_names = [*particle_columns, *pdg_features]
    wrapper = RewardWrapper(
        momentum_indices=tuple(feature_names.index(name) for name in (PX, PY, PZ)),
        position_indices=tuple(feature_names.index(name) for name in (X, Y, Z)),
        mass_index=feature_names.index(MASS),
        charge_index=feature_names.index("charge"),
        energy_terms={
            "kinetic": KineticEnergyReward(),
            "coulomb": CoulombEnergyReward(e_squared=0.00144),
            "yukawa": YukawaEnergyReward(v0=-0.02, gamma_y=1.4),
            "skyrme2": Skyrme2EnergyReward(t1=-1, alpha=0.25),
            "skyrme3": Skyrme3EnergyReward(t_gamma=2, alpha=0.25, gamma=1.46),
        },
        weizsaecker=WeizsaeckerEnergyReward(
            a_v=0.016,
            a_s=0.018,
            a_c=0.00072,
            a_a=0.0235,
            a_p=0.011,
        ),
        regularization_coefficient=0.4,
    )
    # The fixed clustering map belongs to particles surviving the dataset cuts.
    kept_ids = {10: [101, 103, 102, 104, 105], 20: [201, 202], 30: [], 40: []}
    cluster_by_id = {101: 0, 102: 0, 103: 3, 104: 3, 105: 4, 201: 0, 202: 0}
    charge_by_id = {101: 1, 102: 0, 103: 1, 104: 1, 105: 1, 201: 1, 202: 1}
    expected_rewards = {
        10: pair_reward(0.1, 2, 1) + pair_reward(0.2, 4, 2),
        20: pair_reward(0.15, 3, 2),
        30: 0.0,
        40: 0.0,
    }
    # Batch 1 has unequal sizes/padding; batch 2 contains only empty events.
    loader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=collate_events)
    seen_ids = []
    for batch in loader:
        event_ids = batch["event"][:, 0].long().tolist()
        seen_ids.extend(event_ids)
        assert batch["particles"].dtype == torch.float32
        assert batch["particles"].shape[-1] == len(feature_names)
        torch.testing.assert_close(batch["event"][:, 1].long(), batch["lengths"])
        torch.testing.assert_close(batch["mask"].sum(dim=1), batch["lengths"])
        # Invalid padding IDs must be ignored through the collate mask.
        clusters = torch.full(batch["mask"].shape, 999, dtype=torch.int64)
        for row, event_id in enumerate(event_ids):
            n = len(kept_ids[event_id])
            assert batch["lengths"][row].item() == n
            particles = batch["particles"][row, :n]
            assert (
                particles[:, feature_names.index(PARTICLE_ID)].long().tolist()
                == kept_ids[event_id]
            )
            assert particles[:, feature_names.index("charge")].tolist() == [
                charge_by_id[i] for i in kept_ids[event_id]
            ]
            clusters[row, :n] = torch.tensor(
                [cluster_by_id[i] for i in kept_ids[event_id]], dtype=torch.int64
            )

        if use_mst:
            baseline = SpatialMST(
                distance_threshold=4.0,
                momentum_indices=wrapper.momentum_indices,
                position_indices=wrapper.position_indices,
                mass_index=wrapper.mass_index,
            )
            mst_clusters = baseline(batch["particles"], batch["mask"])
            # These pairs have transverse separations, so pair boosts preserve
            # their distances (2, 4, and 3 fm). Compare memberships, not ID values.
            active_pairs = batch["mask"].unsqueeze(-1) & batch["mask"].unsqueeze(-2)
            torch.testing.assert_close(
                (mst_clusters.unsqueeze(-1) == mst_clusters.unsqueeze(-2))[
                    active_pairs
                ],
                (clusters.unsqueeze(-1) == clusters.unsqueeze(-2))[active_pairs],
            )
            clusters = mst_clusters

        reward = wrapper(batch["particles"], clusters, batch["mask"])
        expected = torch.tensor(
            [expected_rewards[i] for i in event_ids], dtype=torch.float32
        )
        assert reward.shape == (len(event_ids),) and reward.dtype == torch.float32
        assert torch.isfinite(reward).all()
        # Allow 1 keV absolute error for dataset float32 encoding and boosts.
        torch.testing.assert_close(reward, expected, rtol=2e-5, atol=1e-6)

        # Exercise the two-input API with padding explicitly excluded in the map.
        negative_padding_ids = torch.where(batch["mask"], clusters, -1)
        torch.testing.assert_close(
            wrapper(batch["particles"], negative_padding_ids), reward
        )
        poisoned = batch["particles"].clone()
        poisoned[~batch["mask"]] = float("nan")
        torch.testing.assert_close(wrapper(poisoned, clusters, batch["mask"]), reward)

    assert seen_ids == [10, 20, 30, 40]
