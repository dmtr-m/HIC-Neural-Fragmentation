"""Species-aware isotope extraction, fixed parent geometry, and conservation."""

import itertools
import math

import pytest
import torch

from model.baselines import MomentumMST, SpatialMST, StableIsotopeFilter
from rewards.coulomb import CoulombEnergyReward
from rewards.kinetic_energy import KineticEnergyReward
from rewards.weizsaecker import WeizsaeckerEnergyReward
from rewards.wrapper import RewardWrapper

INDICES = dict(
    momentum_indices=(4, 7, 1), position_indices=(2, 8, 5), mass_index=3, charge_index=6
)


def write_table(tmp_path, isotopes):
    path = tmp_path / "isotopes.csv"
    path.write_text("N,Z,A\n" + "".join(f"{n},{z},{n+z}\n" for n, z in isotopes))
    return path


@pytest.fixture
def isotope_csv(tmp_path):
    # A small explicit subset of the user's allowed compositions.
    return write_table(tmp_path, [(0, 1), (1, 1), (1, 2), (2, 2), (3, 3)])


def model(isotope_csv, **kwargs):
    return StableIsotopeFilter(isotope_csv, **{**INDICES, **kwargs})


def pack(positions, charge, momentum=None, mass=None, dtype=torch.float64):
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
    events[..., INDICES["charge_index"]] = torch.as_tensor(charge, dtype=dtype)
    return events


def neutron_rich_parent(dtype=torch.float64):
    # The farthest particle is a proton, needed for He-4. Remove neutron 2.
    return pack(
        [[[x, 0, 0] for x in (100, 0, 0, 1, 2)]], [[1, 1, 0, 0, 0]], dtype=dtype
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_largest_isotope_and_species_aware_removal_preserve_all_nucleons(
    isotope_csv, dtype
):
    events = neutron_rich_parent(dtype).requires_grad_()
    parents = torch.full((1, 5), 7, dtype=torch.int64)
    original_events, original_parents = events.detach().clone(), parents.clone()
    labels = model(isotope_csv)(events, parents)
    torch.testing.assert_close(labels, torch.tensor([[0, 0, 1, 0, 0]]))
    torch.testing.assert_close(events, original_events, equal_nan=True)
    torch.testing.assert_close(parents, original_parents)
    assert labels.dtype == torch.int64 and labels.device == events.device
    assert not labels.requires_grad
    assert (labels >= 0).sum() == 5
    assert events[..., INDICES["charge_index"]][labels >= 0].sum() == 2


def test_farthest_excess_of_each_species_is_a_separate_singleton(isotope_csv):
    events = pack(
        [[[x, 0, 0] for x in (0, 4, 2, 12, 1, 5, 3, 20)]], [[1] * 4 + [0] * 4]
    )
    labels = model(isotope_csv)(events, torch.zeros(1, 8, dtype=torch.int64))
    # Largest feasible entry is Li-6, rather than the smaller He-4.
    torch.testing.assert_close(labels, torch.tensor([[0, 0, 0, 1, 0, 0, 0, 2]]))


def test_already_allowed_interleaved_parents_and_event_local_ids_are_preserved(
    isotope_csv,
):
    events = pack(
        [[[i, 0, 0] for i in range(6)]] * 2,
        [[1, 0, 1, 1, 0, 0], [1, 0, 1, 1, 0, 0]],
    )
    parents = torch.tensor([[50, 50, 12, 50, 12, 50]] * 2)
    labels = model(isotope_csv)(events, parents)
    torch.testing.assert_close(labels, torch.tensor([[0, 0, 1, 0, 1, 0]] * 2))


def test_neutron_only_and_proton_only_parents_remain_separate_singletons(isotope_csv):
    events = pack([[[0, 0, 0]] * 4], [[1, 1, 0, 0]])
    # Combining parents would give He-4, but parents may never exchange nucleons.
    labels = model(isotope_csv)(events, torch.tensor([[3, 3, 9, 9]]))
    torch.testing.assert_close(labels, torch.tensor([[0, 1, 2, 3]]))


@pytest.mark.parametrize("outer_species, expected_z", [(0, 18), (1, 16)])
def test_equal_a_isotopes_choose_the_more_compact_retained_core(
    tmp_path, outer_species, expected_z
):
    # S-36 and Ar-36 are actual table entries. Restrict this test's table to
    # those entries so a parent with N=20,Z=18 has two maximal-A choices.
    path = write_table(tmp_path, [(20, 16), (18, 18)])
    charge = torch.tensor([[0] * 20 + [1] * 18])
    positions = torch.zeros(1, 38, 3, dtype=torch.float64)
    indices = torch.where(charge[0] == outer_species)[0][-2:]
    positions[0, indices, 0] = torch.tensor([-100, 100], dtype=torch.float64)
    labels = model(path)(pack(positions, charge), torch.zeros(1, 38, dtype=torch.int64))
    core_id = torch.bincount(labels[0]).argmax()
    core = labels[0] == core_id
    assert core.sum() == 36
    assert charge[0, core].sum() == expected_z
    assert len(torch.unique(labels)) == 3


def test_exact_isotope_and_radius_ties_have_deterministic_order(tmp_path):
    path = write_table(tmp_path, [(18, 18), (20, 16)])
    charge = torch.tensor([[0] * 20 + [1] * 18])
    events = pack(torch.zeros(1, 38, 3), charge)
    labels = model(path)(events, torch.zeros(1, 38, dtype=torch.int64))
    # All compactness scores are zero: lower Z selects S-36. Keep the first
    # 16 equal-radius protons, independently of the CSV entry order.
    torch.testing.assert_close(labels, torch.tensor([[0] * 36 + [1, 2]]))


@pytest.mark.parametrize("unequal_masses", [False, True])
def test_parent_com_boost_changes_radial_ranking_in_frozen_snapshot(
    isotope_csv, unequal_masses
):
    positions = [[[-2.2, 0, -2], [0, 0, 0], [0, 0, 2], [2.2, 0, 0], [0, 0, 0]]]
    charge = [[1, 1, 0, 0, 0]]
    mass = torch.tensor(
        [[1, 2, 3, 4, 5] if unequal_masses else [1] * 5], dtype=torch.float64
    )
    momentum = torch.zeros(1, 5, 3, dtype=torch.float64)
    momentum[..., 2] = 0.75 * mass  # Every nucleon has beta_z=0.6.
    parent = torch.zeros(1, 5, dtype=torch.int64)
    stationary = pack(positions, charge, mass=mass)
    moving = pack(positions, charge, momentum=momentum, mass=mass)
    # The geometric center is zero. Longitudinal r=2 grows to 2.5, beyond
    # transverse r=2.2, so neutron 2 rather than neutron 3 must be removed.
    torch.testing.assert_close(
        model(isotope_csv)(stationary, parent), torch.tensor([[0, 0, 0, 1, 0]])
    )
    torch.testing.assert_close(
        model(isotope_csv)(moving, parent), torch.tensor([[0, 0, 1, 0, 0]])
    )


def test_masks_negative_parents_and_nan_padding_are_ignored(isotope_csv):
    events = pack([[[i, 0, 0] for i in range(6)]], [[1, 1, 0, 0, 0, 0]])
    parents = torch.tensor([[0, 0, 0, 0, -7, 999]])
    mask = torch.tensor([[True, True, True, True, True, False]])
    events[:, 4:] = float("nan")
    expected = torch.tensor([[0, 0, 0, 0, -1, -1]])
    torch.testing.assert_close(model(isotope_csv)(events, parents, mask), expected)
    parents[:, 5] = -1
    torch.testing.assert_close(model(isotope_csv)(events, parents), expected)


@pytest.mark.parametrize("shape", [(0, 0, 10), (2, 0, 10), (0, 3, 10), (2, 3, 10)])
def test_empty_batches_and_fully_masked_inputs(isotope_csv, shape):
    labels = model(isotope_csv)(
        torch.full(shape, float("nan")),
        torch.zeros(shape[:2], dtype=torch.int64),
        torch.zeros(shape[:2], dtype=torch.bool),
    )
    torch.testing.assert_close(labels, torch.full(shape[:2], -1, dtype=torch.int64))


def test_particle_feature_permutations_translation_and_unused_fields(isotope_csv):
    events = neutron_rich_parent()
    parents = torch.zeros(1, 5, dtype=torch.int64)
    reference = model(isotope_csv)(events, parents)
    order = [3, 2, 0, 4, 1]
    restored = model(isotope_csv)(events[:, order], parents)[
        :, torch.argsort(torch.tensor(order))
    ]
    torch.testing.assert_close(
        restored.unsqueeze(-1) == restored.unsqueeze(-2),
        reference.unsqueeze(-1) == reference.unsqueeze(-2),
    )
    feature_order = [5, 3, 8, 0, 9, 2, 7, 1, 6, 4]
    inverse = {old: new for new, old in enumerate(feature_order)}
    permuted = model(
        isotope_csv,
        momentum_indices=tuple(inverse[i] for i in INDICES["momentum_indices"]),
        position_indices=tuple(inverse[i] for i in INDICES["position_indices"]),
        mass_index=inverse[INDICES["mass_index"]],
        charge_index=inverse[INDICES["charge_index"]],
    )
    torch.testing.assert_close(permuted(events[..., feature_order], parents), reference)
    events[..., list(INDICES["position_indices"])] += 1e9
    events[..., [0, 9]] = -999  # Source energy and other unused fields.
    torch.testing.assert_close(model(isotope_csv)(events, parents), reference)


def test_selected_members_match_independent_exhaustive_geometry_reference(isotope_csv):
    generator = torch.Generator().manual_seed(41)
    count = 9
    positions = torch.randn(12, count, 3, generator=generator, dtype=torch.float64)
    momentum = torch.randn(12, count, 3, generator=generator, dtype=torch.float64)
    mass = torch.rand(12, count, generator=generator, dtype=torch.float64) + 0.8
    charge = torch.randint(0, 2, (12, count), generator=generator)
    selector = model(isotope_csv)
    labels = selector(
        pack(positions, charge, momentum, mass),
        torch.zeros(12, count, dtype=torch.int64),
    )
    for row in range(12):
        p, x, m, q = (
            momentum[row].tolist(),
            positions[row].tolist(),
            mass[row].tolist(),
            charge[row].tolist(),
        )
        total_p = [sum(pi[d] for pi in p) for d in range(3)]
        total_e = sum(
            math.sqrt(sum(v * v for v in pi) + mi * mi) for pi, mi in zip(p, m)
        )
        invariant = total_e**2 - sum(v * v for v in total_p)
        center = [sum(xi[d] for xi in x) / count for d in range(3)]
        radii = []
        for xi in x:
            dx = [v - c for v, c in zip(xi, center)]
            # Independent frozen-coordinate identity, not a production boost.
            radii.append(
                sum(v * v for v in dx)
                + sum(v * d for v, d in zip(total_p, dx)) ** 2 / invariant
            )
        candidates = []
        for n, z in selector.isotopes:
            for neutrons in itertools.combinations(
                [i for i in range(count) if q[i] == 0], n
            ):
                for protons in itertools.combinations(
                    [i for i in range(count) if q[i] == 1], z
                ):
                    members = sorted((*neutrons, *protons))
                    candidates.append(
                        (-n - z, sum(radii[i] for i in members), z, n, members)
                    )
        members = min(candidates)[-1] if candidates else []
        expected = list(range(count))
        if members:
            for i in members:
                expected[i] = min(members)
        for i in range(count):
            for j in range(count):
                assert (labels[row, i] == labels[row, j]).item() == (
                    expected[i] == expected[j]
                )


@pytest.mark.parametrize("kind", ["spatial", "momentum"])
def test_both_mst_baselines_filter_into_reward_wrapper(isotope_csv, kind):
    events = neutron_rich_parent()
    baseline = (
        SpatialMST(
            distance_threshold=200,
            **{
                key: INDICES[key]
                for key in ("momentum_indices", "position_indices", "mass_index")
            },
        )
        if kind == "spatial"
        else MomentumMST(
            momentum_threshold=0.1,
            momentum_indices=INDICES["momentum_indices"],
            mass_index=INDICES["mass_index"],
        )
    )
    parents = baseline(events)
    torch.testing.assert_close(parents, torch.zeros(1, 5, dtype=torch.int64))
    labels = model(isotope_csv)(events, parents)
    wrapper = RewardWrapper(
        **INDICES,
        energy_terms={
            "kinetic": KineticEnergyReward(),
            "coulomb": CoulombEnergyReward(e_squared=0.00144),
        },
        weizsaecker=WeizsaeckerEnergyReward(a_v=0.01, a_s=0, a_c=0, a_a=0, a_p=0),
        regularization_coefficient=0.4,
    )
    # He-4 contributes 0.4*(4*a_v), the free neutron contributes zero.
    torch.testing.assert_close(
        wrapper(events, labels),
        torch.tensor([0.016 - 0.00144 / 100], dtype=torch.float64),
    )


def test_singleton_before_the_core_gets_the_first_output_id(isotope_csv):
    events = neutron_rich_parent()[:, [2, 0, 1, 3, 4]]
    labels = model(isotope_csv)(events, torch.zeros(1, 5, dtype=torch.int64))
    torch.testing.assert_close(labels, torch.tensor([[0, 1, 1, 1, 1]]))


@pytest.mark.parametrize(
    "contents, message",
    [
        ("n,z,A\n1,1,2\n", "N, Z, and A columns"),
        ("N,Z,A\n", "at least one isotope"),
        ("N,Z,A\n1.5,1,2\n", "must be integers"),
        ("N,Z,A\n1,1\n", "must be integers"),
        ("N,Z,A\n-1,1,0\n", "A=N\\+Z"),
        ("N,Z,A\n0,0,0\n", "A=N\\+Z"),
        ("N,Z,A\n1,1,3\n", "A=N\\+Z"),
        ("N,Z,A\n1,1,2\n1,1,2\n", "duplicate isotope"),
    ],
)
def test_invalid_isotope_tables_are_rejected(tmp_path, contents, message):
    path = tmp_path / "invalid.csv"
    path.write_text(contents)
    with pytest.raises(ValueError, match=message):
        model(path)


@pytest.mark.parametrize(
    "config, error",
    [
        ({"position_indices": (0, 1)}, ValueError),
        ({"momentum_indices": (4, 4, 1)}, ValueError),
        ({"charge_index": 3}, ValueError),
        ({"mass_index": -1}, ValueError),
        ({"mass_index": True}, TypeError),
        ({"mass_index": 3.0}, TypeError),
    ],
)
def test_invalid_feature_configuration_is_rejected(isotope_csv, config, error):
    with pytest.raises(error):
        model(isotope_csv, **config)


def test_invalid_shapes_dtypes_and_masks_are_rejected(isotope_csv):
    selector = model(isotope_csv)
    events = neutron_rich_parent()
    parents = torch.zeros(1, 5, dtype=torch.int64)
    with pytest.raises(ValueError, match="events must have shape"):
        selector(events[0], parents)
    with pytest.raises(TypeError, match="float32 or float64"):
        selector(events.half(), parents)
    with pytest.raises(ValueError, match="feature index"):
        selector(events[..., :5], parents)
    with pytest.raises(ValueError, match="clusters must be int64"):
        selector(events, parents.float())
    with pytest.raises(ValueError, match="clusters must be int64"):
        selector(events, parents[:, :1])
    with pytest.raises(ValueError, match="mask must be bool"):
        selector(events, parents, torch.ones(1, 5))
    with pytest.raises(ValueError, match="mask must be bool"):
        selector(events, parents, torch.ones(1, 4, dtype=torch.bool))


@pytest.mark.parametrize(
    "index", [*INDICES["momentum_indices"], *INDICES["position_indices"], 3, 6]
)
def test_nonfinite_active_features_are_rejected(isotope_csv, index):
    events = neutron_rich_parent()
    events[0, 0, index] = float("nan")
    with pytest.raises(ValueError, match="must be finite"):
        model(isotope_csv)(events, torch.zeros(1, 5, dtype=torch.int64))


@pytest.mark.parametrize("charge", [-1, 0.5, 2])
def test_non_nucleon_charges_are_rejected(isotope_csv, charge):
    events = neutron_rich_parent()
    events[0, 0, INDICES["charge_index"]] = charge
    with pytest.raises(ValueError, match="charges must be 0"):
        model(isotope_csv)(events, torch.zeros(1, 5, dtype=torch.int64))


@pytest.mark.parametrize("mass", [0, -1])
def test_nonpositive_masses_are_rejected(isotope_csv, mass):
    events = neutron_rich_parent()
    events[0, 0, INDICES["mass_index"]] = mass
    with pytest.raises(ValueError, match="masses must be positive"):
        model(isotope_csv)(events, torch.zeros(1, 5, dtype=torch.int64))


def test_unresolvable_parent_velocity_and_overflow_are_rejected(isotope_csv):
    events = neutron_rich_parent()
    events[..., INDICES["momentum_indices"][2]] = 1e16
    parents = torch.zeros(1, 5, dtype=torch.int64)
    with pytest.raises(ValueError, match="finite and subluminal"):
        model(isotope_csv)(events, parents)
    events[..., INDICES["momentum_indices"][2]] = 1e200
    with pytest.raises(ValueError, match="four-momentum must be finite"):
        model(isotope_csv)(events, parents)
    events[..., list(INDICES["momentum_indices"])] = 0
    events[0, 0, INDICES["position_indices"][0]] = 1e200
    with pytest.raises(ValueError, match="squared radii must be finite"):
        model(isotope_csv)(events, parents)
