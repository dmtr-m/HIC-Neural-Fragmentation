import math

import pytest
import torch

from physics.cluster_frame import cluster_rest_frame, prepare_cluster_rest_frame
from physics.lorentz_boost import lorentz_boost
from rewards.kinetic_energy import KineticEnergyReward


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_totals_for_interleaved_clusters_and_singletons(dtype):
    momenta = torch.tensor(
        [
            [[5, 4, 0, 0], [5, 0, 3, 0], [5, -4, 0, 0], [5, 0, -3, 0], [2, 0, 0, 0]],
            [[3, 0, 0, 0], [5, 0, 3, 0], [3, 0, 0, 0], [5, 0, -3, 0], [2, 0, 0, 0]],
        ],
        dtype=dtype,
    )
    nucleons = {
        "momenta": momenta,
        "spacetime": torch.zeros_like(momenta),
        "mass": torch.tensor([[3, 4, 3, 4, 2]], dtype=dtype).expand(2, -1),
    }
    clusters = torch.tensor([[0, 2, 0, 2, 4]]).expand(2, -1)
    mask = torch.ones(2, 5, dtype=torch.bool)

    result = KineticEnergyReward()(nucleons, clusters, mask)
    # Opposite momenta cancel within each fragment: T0 = 2*(5-3), T2 = 2*(5-4).
    expected = torch.tensor([[4, 0, 2, 0, 0], [0, 0, 2, 0, 0]], dtype=dtype)
    torch.testing.assert_close(result, expected)
    assert result.dtype == dtype


def test_explicit_boost_then_energy_and_gradients_match_cluster_invariants():
    rest_momenta = torch.tensor(
        [[[5, 4, 0, 0], [5, 0, 3, 0], [5, -4, 0, 0], [5, 0, -3, 0]]],
        dtype=torch.float64,
    )
    velocities = torch.tensor(
        [[[0.2, -0.3, 0.4], [-0.1, 0.4, -0.2], [0.2, -0.3, 0.4], [-0.1, 0.4, -0.2]]],
        dtype=torch.float64,
    )
    laboratory = lorentz_boost(rest_momenta, -velocities).detach().requires_grad_()
    mass = torch.tensor([[3, 4, 3, 4]], dtype=torch.float64, requires_grad=True)
    clusters = torch.tensor([[0, 2, 0, 2]])
    mask = torch.ones(1, 4, dtype=torch.bool)
    p4, x4 = cluster_rest_frame(
        laboratory, torch.zeros(1, 4, 3, dtype=torch.float64), clusters, mask
    )

    result = KineticEnergyReward()(
        {"momenta": p4, "spacetime": x4, "mass": mass}, clusters, mask
    )
    torch.testing.assert_close(
        result, torch.tensor([[4, 0, 2, 0]], dtype=torch.float64)
    )

    # For fixed supplied masses, T = sqrt(E_C**2 - P_C**2) - sum(m_i), hence
    # dT/dE_i = E_C/M_C and dT/dp_i = -P_C/M_C for every cluster member.
    expected_gradient = torch.zeros_like(laboratory)
    for cluster_id in (0, 2):
        selected = clusters[0] == cluster_id
        total = laboratory.detach()[0, selected].sum(dim=0)
        invariant_mass = torch.sqrt(total[0].square() - total[1:].square().sum())
        expected_gradient[0, selected, 0] = total[0] / invariant_mass
        expected_gradient[0, selected, 1:] = -total[1:] / invariant_mass
    momentum_gradient, mass_gradient = torch.autograd.grad(
        result.sum(), (laboratory, mass)
    )
    torch.testing.assert_close(momentum_gradient, expected_gradient)
    torch.testing.assert_close(mass_gradient, -torch.ones_like(mass))


def test_nan_padding_and_unassigned_nucleons_have_zero_contribution_and_gradient():
    momenta = torch.tensor(
        [[[5, 4, 0, 0], [float("nan")] * 4, [5, -4, 0, 0], [float("nan")] * 4]],
        dtype=torch.float64,
        requires_grad=True,
    )
    mass = torch.tensor(
        [[3, float("nan"), 3, float("nan")]], dtype=torch.float64, requires_grad=True
    )
    clusters = torch.tensor([[1, 999, 1, -1]])
    mask = torch.tensor([[True, False, True, True]])
    result = KineticEnergyReward()({"momenta": momenta, "mass": mass}, clusters, mask)
    torch.testing.assert_close(
        result, torch.tensor([[0, 4, 0, 0]], dtype=torch.float64)
    )

    result.sum().backward()
    expected_momentum_gradient = torch.zeros_like(momenta)
    expected_momentum_gradient[0, [0, 2], 0] = 1
    torch.testing.assert_close(momenta.grad, expected_momentum_gradient)
    torch.testing.assert_close(
        mass.grad, torch.tensor([[-1, 0, -1, 0]], dtype=torch.float64)
    )


@pytest.mark.parametrize("n_particles", [0, 3])
def test_empty_events_return_zero(n_particles):
    nucleons = {
        "momenta": torch.full((2, n_particles, 4), float("nan")),
        "mass": torch.full((2, n_particles), float("nan")),
    }
    clusters = torch.full((2, n_particles), -1, dtype=torch.int64)
    mask = torch.zeros(2, n_particles, dtype=torch.bool)
    result = KineticEnergyReward()(nucleons, clusters, mask)
    torch.testing.assert_close(result, torch.zeros(2, n_particles))


def test_mass_must_match_particle_dimensions():
    nucleons = {"momenta": torch.zeros(1, 2, 4), "mass": torch.ones(1, 2, 1)}
    with pytest.raises(ValueError, match="mass"):
        KineticEnergyReward()(
            nucleons,
            torch.zeros(1, 2, dtype=torch.int64),
            torch.ones(1, 2, dtype=torch.bool),
        )


@pytest.fixture
def transport_singleton():
    """Frozen local-data sample, with no runtime dependency on data/.

    data/urqmd_parquet/xecs_hse.parquet, event 0, particle 0: a status-0
    proton with pz > 0. Momenta/energy are in GeV. Its stored invariant mass
    is approximately 0.901681898 GeV, rather than the model mass 0.938 GeV.
    """
    laboratory = torch.tensor(
        [
            [
                [
                    1.6294947862625122,
                    -0.15115642547607422,
                    -0.08049425482749939,
                    1.3464380502700806,
                ]
            ]
        ],
        dtype=torch.float64,
    )
    mass = torch.tensor([[0.938]], dtype=torch.float64)
    clusters = torch.zeros(1, 1, dtype=torch.int64)
    mask = torch.ones(1, 1, dtype=torch.bool)
    positions = torch.zeros(1, 1, 3, dtype=torch.float64)
    return laboratory, mass, positions, clusters, mask


def test_stored_transport_energy_disagrees_with_supplied_mass(
    transport_singleton,
):
    laboratory, mass, _, _, _ = transport_singleton
    invariant_mass = math.sqrt(
        laboratory[0, 0, 0].item() ** 2
        - sum(value**2 for value in laboratory[0, 0, 1:].tolist())
    )
    assert invariant_mass == pytest.approx(0.9016818980209572)
    assert abs(invariant_mass - mass.item()) > 0.03


def test_on_shell_preparation_restores_zero_transport_singleton_kinetic_energy(
    transport_singleton,
):
    laboratory, mass, positions, clusters, mask = transport_singleton
    # Source E is excluded from both the fragment velocity and kinetic energy.
    p4, x4 = prepare_cluster_rest_frame(
        laboratory[..., 1:], positions, mass, clusters, mask
    )
    result = KineticEnergyReward()(
        {"momenta": p4, "spacetime": x4, "mass": mass}, clusters, mask
    )
    torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=1e-12)


def test_on_shell_preparation_preserves_internal_energy_of_moving_fragments():
    # Unequal masses and separate velocities exercise energy reconstruction
    # before beta_C = sum(p_i) / sum(E_i), including sparse fragment IDs.
    mass = torch.tensor([[0.938, 1.2, 0.94, 1.3]], dtype=torch.float64)
    rest_spatial = torch.tensor(
        [[[0.1, 0.2, 0], [0, 0.3, 0], [-0.1, -0.2, 0], [0, -0.3, 0]]],
        dtype=torch.float64,
    )
    rest_energy = torch.sqrt(rest_spatial.square().sum(dim=-1) + mass.square())
    rest = torch.cat((rest_energy.unsqueeze(-1), rest_spatial), dim=-1)
    velocities = torch.tensor(
        [[[0.2, -0.3, 0.4], [-0.1, 0.4, -0.2], [0.2, -0.3, 0.4], [-0.1, 0.4, -0.2]]],
        dtype=torch.float64,
    )
    laboratory = lorentz_boost(rest, -velocities)
    clusters = torch.tensor([[0, 2, 0, 2]])
    mask = torch.ones(1, 4, dtype=torch.bool)
    p4, x4 = prepare_cluster_rest_frame(
        laboratory[..., 1:],
        torch.zeros(1, 4, 3, dtype=torch.float64),
        mass,
        clusters,
        mask,
    )
    torch.testing.assert_close(p4, rest)
    result = KineticEnergyReward()(
        {"momenta": p4, "spacetime": x4, "mass": mass}, clusters, mask
    )
    expected = torch.zeros_like(mass)
    expected[0, 0] = (rest_energy - mass)[0, [0, 2]].sum()
    expected[0, 2] = (rest_energy - mass)[0, [1, 3]].sum()
    torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-14)
