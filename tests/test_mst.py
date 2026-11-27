"""Pair-rest-frame geometry, connectivity, and the reward-compatible interface."""

import math

import pytest
import torch

from model.baselines import SpatialMST

INDICES = dict(momentum_indices=(4, 7, 1), position_indices=(2, 8, 5), mass_index=3)


def pack(positions, momentum=None, mass=None, dtype=torch.float64):
    positions = torch.as_tensor(positions, dtype=dtype)
    events = torch.full((*positions.shape[:2], 10), float("nan"), dtype=dtype)
    events[..., list(INDICES["position_indices"])] = positions
    events[..., list(INDICES["momentum_indices"])] = (
        torch.zeros_like(positions)
        if momentum is None
        else torch.as_tensor(momentum, dtype=dtype)
    )
    events[..., INDICES["mass_index"]] = (
        1 if mass is None else torch.as_tensor(mass, dtype=dtype)
    )
    return events


def model(cutoff=3.0, **kwargs):
    return SpatialMST(distance_threshold=cutoff, **{**INDICES, **kwargs})


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_chains_duplicates_singletons_and_event_local_ids(dtype):
    events = pack(
        [
            [[0, 0, 0], [3, 0, 0], [6, 0, 0], [20, 0, 0], [20, 0, 0]],
            [[0, 0, 0], [0, 0, 4], [0, 0, 8], [0, 0, 12], [0, 0, 16]],
        ],
        dtype=dtype,
    ).requires_grad_()
    labels = model()(events)
    torch.testing.assert_close(labels, torch.tensor([[0, 0, 0, 1, 1], [0, 1, 2, 3, 4]]))
    assert labels.dtype == torch.int64 and labels.device == events.device
    assert not labels.requires_grad


def test_distance_is_euclidean_in_three_dimensions():
    events = pack([[[0, 0, 0], [2, 2, 0], [2, 2, 2]]])
    torch.testing.assert_close(model(2.5)(events), torch.tensor([[0, 1, 1]]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_longitudinal_boost_changes_links_but_transverse_boost_does_not(dtype):
    # Equal velocities beta_z=0.6, gamma=1.25. Only longitudinal lengths grow.
    events = pack(
        [[[0, 0, 0], [0, 0, 2]], [[0, 0, 0], [2, 0, 0]]],
        momentum=[[[0, 0, 0.75], [0, 0, 0.75]]] * 2,
        dtype=dtype,
    )
    torch.testing.assert_close(model(2.25)(events), torch.tensor([[0, 1], [0, 0]]))
    # Exact boosted-distance boundary is included (2 * gamma = 2.5).
    torch.testing.assert_close(model(2.5)(events), torch.zeros(2, 2, dtype=torch.int64))


def test_each_pair_has_its_own_frame_instead_of_one_event_or_fragment_frame():
    events = pack(
        [[[0, 0, 0], [0, 0, 2], [0, 0, 4]]],
        momentum=[[[0, 0, 0], [0, 0, 0], [0, 0, 3]]],
    )
    # Pair 0,1 is stationary: d*=2. Pair 1,2 has d*~2.885 and fails.
    # A single event boost would give both links d*~2.459 and join all three.
    torch.testing.assert_close(model(2.5)(events), torch.tensor([[0, 0, 1]]))


def test_explicit_unequal_masses_determine_pair_velocity():
    events = pack(
        [[[0, 0, 0], [0, 0, 2]]],
        momentum=[[[0, 0, 0.75], [0, 0, 1.5]]],
        mass=[[1, 2]],
    )
    # Both particles again have beta_z=0.6, despite their different masses.
    torch.testing.assert_close(model(2.4)(events), torch.tensor([[0, 1]]))
    torch.testing.assert_close(model(2.6)(events), torch.tensor([[0, 0]]))


def test_no_momentum_cut_or_charge_stability_filter_and_stored_energy_is_ignored():
    events = pack(
        [[[0, 0, 0], [1, 0, 0]]],
        momentum=[[[0, 0, 100], [0, 0, -100]]],
    )
    # Large opposite momenta give a stationary pair frame, with no extra cut.
    events[..., 6] = 1  # Two protons; no (A,Z) stability selection.
    torch.testing.assert_close(model()(events), torch.tensor([[0, 0]]))
    events[..., [0, 6, 9]] = -999  # Unused source energy/charge features.
    torch.testing.assert_close(model()(events), torch.tensor([[0, 0]]))


def test_masked_particles_cannot_bridge_fragments_and_nan_padding_is_ignored():
    events = pack([[[0, 0, 0], [2, 0, 0], [4, 0, 0], [6, 0, 0]]])
    mask = torch.tensor([[True, False, True, False]])
    expected = torch.tensor([[0, -1, 1, -1]])
    torch.testing.assert_close(model(2.1)(events, mask), expected)
    events[~mask] = float("nan")
    torch.testing.assert_close(model(2.1)(events, mask), expected)


@pytest.mark.parametrize("shape", [(2, 0, 10), (0, 3, 10), (2, 3, 10)])
def test_empty_batches_and_fully_masked_events(shape):
    events = torch.full(shape, float("nan"))
    labels = model()(events, torch.zeros(shape[:2], dtype=torch.bool))
    torch.testing.assert_close(labels, torch.full(shape[:2], -1, dtype=torch.int64))


def test_particle_and_feature_permutations_preserve_partitions():
    events = pack([[[0, 0, 0], [2, 0, 0], [10, 0, 0], [12, 0, 0]]])
    reference = model()(events)
    particle_order = [2, 0, 3, 1]
    labels = model()(events[:, particle_order])
    inverse_order = torch.argsort(torch.tensor(particle_order))
    restored = labels[:, inverse_order]
    torch.testing.assert_close(
        restored.unsqueeze(-1) == restored.unsqueeze(-2),
        reference.unsqueeze(-1) == reference.unsqueeze(-2),
    )
    feature_order = [5, 3, 8, 0, 9, 2, 7, 1, 6, 4]
    inverse = {old: new for new, old in enumerate(feature_order)}
    permuted = model(
        momentum_indices=tuple(inverse[i] for i in INDICES["momentum_indices"]),
        position_indices=tuple(inverse[i] for i in INDICES["position_indices"]),
        mass_index=inverse[INDICES["mass_index"]],
    )
    torch.testing.assert_close(permuted(events[..., feature_order]), reference)


@pytest.mark.parametrize("cutoff", [1.0, 2.5, 5.0])
def test_neighbor_prefilter_and_boosts_match_independent_all_pairs_reference(cutoff):
    generator = torch.Generator().manual_seed(42)
    positions = torch.randn(2, 20, 3, generator=generator, dtype=torch.float64) * 3
    momentum = torch.randn(2, 20, 3, generator=generator, dtype=torch.float64) * 2
    mass = torch.rand(2, 20, generator=generator, dtype=torch.float64) + 0.8
    labels = model(cutoff)(pack(positions, momentum, mass))
    for row in range(2):
        # Independent scalar identity for t_i=t_j=0:
        # d*^2 = |dx|^2 + (P_ij . dx)^2 / M_ij^2.
        adjacency = [set() for _ in range(20)]
        for i in range(20):
            for j in range(i):
                pi, pj = momentum[row, i].tolist(), momentum[row, j].tolist()
                ei = math.sqrt(sum(p * p for p in pi) + mass[row, i].item() ** 2)
                ej = math.sqrt(sum(p * p for p in pj) + mass[row, j].item() ** 2)
                total = [p + q for p, q in zip(pi, pj)]
                dx = (positions[row, i] - positions[row, j]).tolist()
                invariant = (ei + ej) ** 2 - sum(p * p for p in total)
                distance_squared = sum(x * x for x in dx) + (
                    sum(p * x for p, x in zip(total, dx)) ** 2 / invariant
                )
                if distance_squared <= cutoff**2:
                    adjacency[i].add(j)
                    adjacency[j].add(i)
        for i in range(20):
            reachable, pending = {i}, [i]
            while pending:
                for j in adjacency[pending.pop()]:
                    if j not in reachable:
                        reachable.add(j)
                        pending.append(j)
            assert {
                j for j in range(20) if labels[row, j] == labels[row, i]
            } == reachable


@pytest.mark.parametrize("cutoff", [0, -1, float("nan"), float("inf")])
def test_invalid_cutoff_is_rejected(cutoff):
    with pytest.raises(ValueError, match="distance_threshold"):
        model(cutoff)


@pytest.mark.parametrize(
    "config, error",
    [
        ({"position_indices": (0, 1)}, ValueError),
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


@pytest.mark.parametrize(
    "index", [*INDICES["position_indices"], *INDICES["momentum_indices"], 3]
)
def test_nonfinite_active_inputs_are_rejected(index):
    events = pack([[[0, 0, 0]]])
    events[..., index] = float("nan")
    with pytest.raises(ValueError, match="must be finite"):
        model()(events)


def test_nonpositive_mass_is_rejected():
    with pytest.raises(ValueError, match="masses must be positive"):
        model()(pack([[[0, 0, 0]]], mass=[[0]]))


def test_overflowing_on_shell_energies_cannot_create_a_stationary_pair_frame():
    events = pack(
        [[[0, 0, 0], [0, 0, 2]]],
        momentum=[[[0, 0, 1e200], [0, 0, 1e200]]],
    )
    # Infinite reconstructed energies used to yield beta=0, accepting the edge.
    with pytest.raises(ValueError, match="on-shell energies must be finite"):
        model()(events)
