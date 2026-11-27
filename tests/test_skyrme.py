import math

import pytest
import torch

from physics.skyrme import interaction_density
from rewards.skyrme2 import Skyrme2EnergyReward
from rewards.skyrme3 import Skyrme3EnergyReward

ALPHA = 0.25
T1 = -6.0
T_GAMMA = 7.0
GAMMA = 1.46


def make_reward(kind):
    if kind == 2:
        return Skyrme2EnergyReward(t1=T1, alpha=ALPHA)
    return Skyrme3EnergyReward(t_gamma=T_GAMMA, alpha=ALPHA, gamma=GAMMA)


def pair_energy(kind, separation):
    rho = (ALPHA / math.pi) ** 1.5 * math.exp(-ALPHA * separation**2)
    if kind == 2:
        return T1 * rho
    return 2 * T_GAMMA / (GAMMA + 1) ** 2.5 * rho**GAMMA


@pytest.mark.parametrize("kind", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_two_nucleon_energy_has_correct_normalization(kind, dtype):
    spacetime = torch.tensor([[[0, 0, 0, 0], [0, 2, 0, 0]]], dtype=dtype)
    result = make_reward(kind)(
        {"spacetime": spacetime, "charge": torch.zeros(1, 2)},
        torch.zeros(1, 2, dtype=torch.int64),
        torch.ones(1, 2, dtype=torch.bool),
    )
    expected = torch.tensor([[pair_energy(kind, 2), 0]], dtype=dtype)
    torch.testing.assert_close(result, expected)
    assert result.dtype == dtype


@pytest.mark.parametrize("kind", [2, 3])
def test_interleaved_fragments_and_events_match_scalar_reference(kind):
    spacetime = torch.tensor(
        [
            [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 2, 0, 0],
                [0, 1, 0, 0],
                [0, 4, 0, 0],
                [0, 10, 0, 0],
            ],
            [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 2, 0, 0],
                [0, 2, 0, 0],
                [0, 99, 0, 0],
            ],
        ],
        dtype=torch.float64,
    )
    clusters = torch.tensor([[0, 2, 0, 2, 0, 5]]).expand(2, -1)
    mask = torch.ones(2, 6, dtype=torch.bool)
    expected = torch.zeros(2, 6, dtype=torch.float64)
    expected_density = torch.zeros(2, 6, dtype=torch.float64)
    # Independent scalar evaluation of Eq. (3.9) and the energy functional.
    for b in range(2):
        for i in range(6):
            rho = 0.0
            for j in range(6):
                if i == j or clusters[b, i] != clusters[b, j]:
                    continue
                distance_squared = sum(
                    float(spacetime[b, i, k] - spacetime[b, j, k]) ** 2
                    for k in (1, 2, 3)
                )
                rho += (ALPHA / math.pi) ** 1.5 * math.exp(-ALPHA * distance_squared)
            expected_density[b, i] = rho
            energy = (
                0.5 * T1 * rho
                if kind == 2
                else T_GAMMA / (GAMMA + 1) ** 2.5 * rho**GAMMA
            )
            expected[b, clusters[b, i]] += energy

    density = interaction_density(spacetime, clusters, mask, ALPHA)
    torch.testing.assert_close(density, expected_density)
    result = make_reward(kind)({"spacetime": spacetime}, clusters, mask)
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("kind", [2, 3])
def test_coincident_nucleons_are_finite_and_singletons_have_zero_energy(kind):
    spacetime = torch.zeros(1, 4, 4, dtype=torch.float64, requires_grad=True)
    clusters = torch.tensor([[0, 0, 0, 3]])
    result = make_reward(kind)(
        {"spacetime": spacetime}, clusters, torch.ones(1, 4, dtype=torch.bool)
    )
    overlap = (ALPHA / math.pi) ** 1.5
    # Three coincident members each see two neighbors; the singleton sees none.
    expected_energy = (
        3 * T1 * overlap
        if kind == 2
        else 3 * T_GAMMA / (GAMMA + 1) ** 2.5 * (2 * overlap) ** GAMMA
    )
    torch.testing.assert_close(
        result, torch.tensor([[expected_energy, 0, 0, 0]], dtype=torch.float64)
    )
    result.sum().backward()
    torch.testing.assert_close(spacetime.grad, torch.zeros_like(spacetime))


@pytest.mark.parametrize("kind", [2, 3])
def test_position_gradients_and_nan_padding(kind):
    spacetime = torch.tensor(
        [[[0, 0, 0, 0], [float("nan")] * 4, [0, 2, 0, 0], [float("nan")] * 4]],
        dtype=torch.float64,
        requires_grad=True,
    )
    result = make_reward(kind)(
        {"spacetime": spacetime},
        torch.tensor([[1, 999, 1, -1]]),
        torch.tensor([[True, False, True, True]]),
    )
    energy = pair_energy(kind, 2)
    torch.testing.assert_close(
        result, torch.tensor([[0, energy, 0, 0]], dtype=torch.float64)
    )
    result.sum().backward()
    # U(r) is proportional to exp(-alpha*r**2) or exp(-alpha*gamma*r**2).
    exponent = 1 if kind == 2 else GAMMA
    radial_derivative = -2 * ALPHA * exponent * 2 * energy
    expected_gradient = torch.zeros_like(spacetime)
    expected_gradient[0, 0, 1] = -radial_derivative
    expected_gradient[0, 2, 1] = radial_derivative
    torch.testing.assert_close(spacetime.grad, expected_gradient)


@pytest.mark.parametrize("kind", [2, 3])
@pytest.mark.parametrize("n_particles", [0, 3])
def test_empty_events_return_zero(kind, n_particles):
    result = make_reward(kind)(
        {"spacetime": torch.full((2, n_particles, 4), float("nan"))},
        torch.full((2, n_particles), -1, dtype=torch.int64),
        torch.zeros(2, n_particles, dtype=torch.bool),
    )
    torch.testing.assert_close(result, torch.zeros(2, n_particles))


@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0])
def test_density_exponent_and_field_to_energy_conversion(gamma):
    spacetime = torch.tensor([[[0, 0, 0, 0], [0, 2, 0, 0]]], dtype=torch.float64)
    rho = (ALPHA / math.pi) ** 1.5 * math.exp(-1)
    # Eq. (3.12) supplies the field; energy per member is field/(gamma+1).
    field = T_GAMMA / (gamma + 1) ** 1.5 * rho**gamma
    result = Skyrme3EnergyReward(t_gamma=T_GAMMA, alpha=ALPHA, gamma=gamma)(
        {"spacetime": spacetime},
        torch.zeros(1, 2, dtype=torch.int64),
        torch.ones(1, 2, dtype=torch.bool),
    )
    expected = torch.tensor([[2 * field / (gamma + 1), 0]], dtype=torch.float64)
    torch.testing.assert_close(result, expected)


def test_fractional_power_at_zero_density_has_finite_zero_gradients():
    spacetime = torch.tensor(
        [[[0, 0, 0, 0], [0, 10000, 0, 0], [0, 0, 0, 0]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    result = Skyrme3EnergyReward(t_gamma=1, alpha=ALPHA, gamma=0.5)(
        {"spacetime": spacetime},
        torch.tensor([[0, 0, 2]]),
        torch.ones(1, 3, dtype=torch.bool),
    )
    torch.testing.assert_close(result, torch.zeros(1, 3, dtype=torch.float64))
    result.sum().backward()
    torch.testing.assert_close(spacetime.grad, torch.zeros_like(spacetime))


@pytest.mark.parametrize(
    "reward_class,kwargs,parameter",
    [
        (Skyrme2EnergyReward, {"t1": float("nan"), "alpha": ALPHA}, "t1"),
        (Skyrme2EnergyReward, {"t1": T1, "alpha": 0}, "alpha"),
        (
            Skyrme3EnergyReward,
            {"t_gamma": float("inf"), "alpha": ALPHA, "gamma": GAMMA},
            "t_gamma",
        ),
        (
            Skyrme3EnergyReward,
            {"t_gamma": T_GAMMA, "alpha": ALPHA, "gamma": 0},
            "gamma",
        ),
        (
            Skyrme3EnergyReward,
            {"t_gamma": T_GAMMA, "alpha": float("nan"), "gamma": GAMMA},
            "alpha",
        ),
    ],
)
def test_invalid_parameters_raise(reward_class, kwargs, parameter):
    with pytest.raises(ValueError, match=parameter):
        reward_class(**kwargs)
