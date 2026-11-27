"""Pair-COM momentum cuts, invariant references, and baseline compatibility."""

import math

import pytest
import torch

from model.baselines import MomentumMST

INDICES = dict(momentum_indices=(4, 7, 1), mass_index=3)


def pack(momentum, mass=None, dtype=torch.float64):
    momentum = torch.as_tensor(momentum, dtype=dtype)
    events = torch.full((*momentum.shape[:2], 10), float("nan"), dtype=dtype)
    events[..., list(INDICES["momentum_indices"])] = momentum
    events[..., INDICES["mass_index"]] = (
        1 if mass is None else torch.as_tensor(mass, dtype=dtype)
    )
    return events


def model(cutoff=0.21, **kwargs):
    return MomentumMST(momentum_threshold=cutoff, **{**INDICES, **kwargs})


def boost_z(momentum, mass, beta):
    """Independent inverse z boost, to construct moving input fixtures."""
    energy = torch.sqrt(momentum.square().sum(-1) + mass.square())
    boosted = momentum.clone()
    boosted[..., 2] = (momentum[..., 2] + beta * energy) / math.sqrt(1 - beta**2)
    return boosted


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_chains_duplicates_singletons_and_event_local_ids(dtype):
    events = pack(
        [
            [[0, 0, p] for p in (0, 0.2, 0.4, 2, 2)],
            [[0, 0, p] for p in (0, 0.5, 1, 1.5, 2)],
        ],
        dtype=dtype,
    ).requires_grad_()
    labels = model()(events)
    torch.testing.assert_close(labels, torch.tensor([[0, 0, 0, 1, 1], [0, 1, 2, 3, 4]]))
    assert labels.dtype == torch.int64 and labels.device == events.device
    assert not labels.requires_grad


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cutoff_uses_full_difference_including_boundary_and_three_dimensions(dtype):
    # Stationary pair frames: the full difference is exactly 0.5, not k*=0.25.
    events = pack([[[-0.25, 0, 0], [0.25, 0, 0]]], dtype=dtype)
    torch.testing.assert_close(model(0.49)(events), torch.tensor([[0, 1]]))
    torch.testing.assert_close(model(0.5)(events), torch.tensor([[0, 0]]))
    # All three components contribute: |difference|=sqrt(3)/4 ~= 0.433.
    events = pack([[[-0.125] * 3, [0.125] * 3]], dtype=dtype)
    torch.testing.assert_close(model(0.4)(events), torch.tensor([[0, 1]]))
    torch.testing.assert_close(model(0.44)(events), torch.tensor([[0, 0]]))


@pytest.mark.parametrize("axis", [0, 2])
def test_common_longitudinal_and_transverse_boosts_preserve_pair_cut(axis):
    momentum = torch.zeros(1, 2, 3, dtype=torch.float64)
    momentum[0, :, axis] = torch.tensor([-0.25, 0.25])
    mass = torch.ones(1, 2, dtype=torch.float64)
    boosted = boost_z(momentum, mass, beta=0.6)
    # Longitudinal input difference is gamma*0.5=0.625. A lab-momentum tree
    # at radius 0.55 would incorrectly omit this accepted pair.
    if axis == 2:
        assert torch.linalg.vector_norm(boosted[0, 0] - boosted[0, 1]) > 0.55
    events = pack(boosted, mass)
    torch.testing.assert_close(model(0.55)(events), torch.tensor([[0, 0]]))
    torch.testing.assert_close(model(0.45)(events), torch.tensor([[0, 1]]))


def test_each_pair_uses_its_own_frame_independently_of_spectators():
    events = pack([[[0, 0, 0], [0, 0, 0.5], [0, 0, 3]]])
    # q*_01 ~= 0.486, but using the entire event's boost gives ~= 0.563.
    # The spectator must not change the accepted link at a 0.55 cutoff.
    torch.testing.assert_close(model(0.55)(events), torch.tensor([[0, 0, 1]]))
    torch.testing.assert_close(model(0.55)(events[:, :2]), torch.tensor([[0, 0]]))


def test_unequal_masses_with_identical_velocities_have_zero_relative_momentum():
    # beta_z=0.6 for both, despite an input momentum difference of 0.75.
    events = pack([[[0, 0, 0.75], [0, 0, 1.5]]], mass=[[1, 2]])
    torch.testing.assert_close(model(0.01)(events), torch.tensor([[0, 0]]))
    events[..., INDICES["mass_index"]] = 1
    torch.testing.assert_close(model(0.01)(events), torch.tensor([[0, 1]]))


def test_unequal_masses_require_boosting_the_energy_difference_too():
    momentum = torch.tensor([[[0, 0, 0.25], [0, 0, -0.25]]], dtype=torch.float64)
    mass = torch.tensor([[1, 2]], dtype=torch.float64)
    events = pack(boost_z(momentum, mass, beta=0.6), mass)
    # The pair has unequal rest energies, but still |p_i* - p_j*|=2k*=0.5.
    torch.testing.assert_close(model(0.55)(events), torch.tensor([[0, 0]]))
    torch.testing.assert_close(model(0.45)(events), torch.tensor([[0, 1]]))


def test_positions_charge_and_stored_source_energy_are_ignored():
    events = pack([[[0, 0, 0.75], [0, 0, 0.75]]])
    # Unused columns are initially NaN, including all coordinates.
    torch.testing.assert_close(model()(events), torch.tensor([[0, 0]]))
    events[..., [0, 2, 5, 6, 8, 9]] = -999
    events[0, :, 2] = torch.tensor([-1e12, 1e12])
    torch.testing.assert_close(model()(events), torch.tensor([[0, 0]]))


def test_minimal_momentum_and_mass_features_are_sufficient():
    events = torch.tensor([[[0, 0, 0, 1], [0, 0, 0, 1.0]]])
    baseline = MomentumMST(
        momentum_threshold=0.1, momentum_indices=(0, 1, 2), mass_index=3
    )
    torch.testing.assert_close(baseline(events), torch.tensor([[0, 0]]))


def test_masked_particles_cannot_bridge_and_nan_padding_is_ignored():
    events = pack([[[0, 0, p] for p in (0, 0.2, 0.4, 0.6)]])
    mask = torch.tensor([[True, False, True, False]])
    expected = torch.tensor([[0, -1, 1, -1]])
    torch.testing.assert_close(model()(events, mask), expected)
    events[~mask] = float("nan")
    torch.testing.assert_close(model()(events, mask), expected)


@pytest.mark.parametrize("shape", [(0, 0, 10), (2, 0, 10), (0, 3, 10), (2, 3, 10)])
def test_empty_batches_and_fully_masked_events(shape):
    events = torch.full(shape, float("nan"))
    labels = model()(events, torch.zeros(shape[:2], dtype=torch.bool))
    torch.testing.assert_close(labels, torch.full(shape[:2], -1, dtype=torch.int64))


def test_particle_and_feature_permutations_preserve_partitions():
    events = pack([[[0, 0, p] for p in (0, 0.1, 2, 2.1)]])
    reference = model(0.15)(events)
    order = [2, 0, 3, 1]
    restored = model(0.15)(events[:, order])[:, torch.argsort(torch.tensor(order))]
    torch.testing.assert_close(
        restored.unsqueeze(-1) == restored.unsqueeze(-2),
        reference.unsqueeze(-1) == reference.unsqueeze(-2),
    )
    feature_order = [5, 3, 8, 0, 9, 2, 7, 1, 6, 4]
    inverse = {old: new for new, old in enumerate(feature_order)}
    permuted = model(
        0.15,
        momentum_indices=tuple(inverse[i] for i in INDICES["momentum_indices"]),
        mass_index=inverse[INDICES["mass_index"]],
    )
    torch.testing.assert_close(permuted(events[..., feature_order]), reference)


@pytest.mark.parametrize("beta", [-0.9, 0.6, 0.9])
def test_common_event_boosts_rotations_and_unit_changes_preserve_partitions(beta):
    momentum = torch.tensor(
        [[[0, 0, 0], [0, 0, 0.5], [0.2, 0.1, 3]]], dtype=torch.float64
    )
    mass = torch.tensor([[1, 1, 2]], dtype=torch.float64)
    reference = model(0.55)(pack(momentum, mass))
    moved = boost_z(momentum, mass, beta)
    # A rotation of the moving system, then a GeV -> MeV rescaling.
    rotated = moved[..., [1, 2, 0]] * torch.tensor([-1, 1, -1])
    torch.testing.assert_close(model(0.55)(pack(rotated, mass)), reference)
    torch.testing.assert_close(model(550)(pack(rotated * 1000, mass * 1000)), reference)


@pytest.mark.parametrize("cutoff", [0.5, 1.5, 3.0])
def test_pair_links_match_independent_invariant_two_body_reference(cutoff):
    generator = torch.Generator().manual_seed(42)
    momentum = torch.randn(128, 2, 3, generator=generator, dtype=torch.float64) * 1.2
    mass = torch.rand(128, 2, generator=generator, dtype=torch.float64) + 0.8
    labels = model(cutoff)(pack(momentum, mass))
    expected = []
    for p, m in zip(momentum.tolist(), mass.tolist()):
        energies = [math.sqrt(sum(x * x for x in pi) + mi * mi) for pi, mi in zip(p, m)]
        s = (energies[0] + energies[1]) ** 2 - sum((pi + pj) ** 2 for pi, pj in zip(*p))
        # Kallen two-body relation: (2k*)^2=lambda(s,m_i^2,m_j^2)/s.
        # This reference uses no production kinematics or Lorentz transforms.
        difference_squared = (s - (m[0] + m[1]) ** 2) * (s - (m[0] - m[1]) ** 2) / s
        expected.append(difference_squared <= cutoff**2)
    torch.testing.assert_close(labels[:, 0] == labels[:, 1], torch.tensor(expected))


@pytest.mark.parametrize("cutoff", [0, -1, float("nan"), float("inf")])
def test_invalid_cutoff_is_rejected(cutoff):
    with pytest.raises(ValueError, match="momentum_threshold"):
        model(cutoff)


@pytest.mark.parametrize(
    "config, error",
    [
        ({"momentum_indices": (0, 1)}, ValueError),
        ({"momentum_indices": (4, 4, 1)}, ValueError),
        ({"mass_index": 1}, ValueError),
        ({"mass_index": -1}, ValueError),
        ({"mass_index": True}, TypeError),
        ({"mass_index": 3.0}, TypeError),
    ],
)
def test_invalid_feature_configuration_is_rejected(config, error):
    with pytest.raises(error):
        model(**config)


def test_invalid_shapes_dtypes_and_masks_are_rejected():
    baseline = model()
    events = pack([[[0, 0, 0]]])
    with pytest.raises(ValueError, match="events must have shape"):
        baseline(events[0])
    with pytest.raises(TypeError, match="float32 or float64"):
        baseline(events.half())
    with pytest.raises(ValueError, match="feature index"):
        baseline(events[..., :5])
    with pytest.raises(ValueError, match="mask must be bool"):
        baseline(events, torch.ones(1, 1))
    with pytest.raises(ValueError, match="mask must be bool"):
        baseline(events, torch.ones(1, 2, dtype=torch.bool))


@pytest.mark.parametrize("index", [*INDICES["momentum_indices"], 3])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_active_inputs_are_rejected(index, value):
    events = pack([[[0, 0, 0]]])
    events[..., index] = value
    with pytest.raises(ValueError, match="must be finite"):
        model()(events)


@pytest.mark.parametrize("mass", [0, -1])
def test_nonpositive_mass_is_rejected(mass):
    with pytest.raises(ValueError, match="masses must be positive"):
        model()(pack([[[0, 0, 0]]], mass=[[mass]]))


def test_unresolvable_pair_velocity_and_overflowing_energies_are_rejected():
    # In float64 the mass correction is lost and beta rounds to exactly 1.
    events = pack([[[0, 0, 1e16], [0, 0, 1e16]]])
    with pytest.raises(ValueError, match="finite and subluminal"):
        model()(events)
    events = pack([[[0, 0, 1e200], [0, 0, 1e200]]])
    with pytest.raises(ValueError, match="on-shell energies must be finite"):
        model()(events)
