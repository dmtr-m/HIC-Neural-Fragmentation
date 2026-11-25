import math

import pytest
import torch

from rewards.yukawa import YukawaEnergyReward


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_all_nucleon_pairs_counted_once_and_events_are_independent(dtype):
    spacetime = torch.tensor(
        [
            [[0, 0, 0, 0], [0, 2, 0, 0], [0, 4, 0, 0]],
            [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0]],
        ],
        dtype=dtype,
    )
    nucleons = {"spacetime": spacetime, "charge": torch.zeros(2, 3)}
    result = YukawaEnergyReward(v0=-4, gamma_y=2)(
        nucleons,
        torch.ones(2, 3, dtype=torch.int64),
        torch.ones(2, 3, dtype=torch.bool),
    )
    expected = torch.zeros(2, 3, dtype=dtype)
    expected[0, 1] = -4 / math.e - math.exp(-2)
    expected[1, 1] = -2 * math.exp(-2) - 0.5 * math.exp(-4)
    torch.testing.assert_close(result, expected)
    assert result.dtype == dtype


def test_full_spatial_distance_and_independent_fragments():
    spacetime = torch.tensor(
        [[[0, 0, 0, 0], [0, 100, 0, 0], [0, 3, 4, 0], [0, 3, 4, 0]]],
        dtype=torch.float64,
    )
    # The last particle is coincident with particle 2, but belongs to a singleton.
    clusters = torch.tensor([[0, 1, 0, 3]])
    result = YukawaEnergyReward(v0=-10, gamma_y=5)(
        {"spacetime": spacetime}, clusters, torch.ones(1, 4, dtype=torch.bool)
    )
    expected = torch.tensor([[-2 / math.e, 0, 0, 0]], dtype=torch.float64)
    torch.testing.assert_close(result, expected)


def test_position_gradients_and_nan_padding():
    spacetime = torch.tensor(
        [[[0, 0, 0, 0], [float("nan")] * 4, [0, 2, 0, 0], [float("nan")] * 4]],
        dtype=torch.float64,
        requires_grad=True,
    )
    result = YukawaEnergyReward(v0=-4, gamma_y=2)(
        {"spacetime": spacetime},
        torch.tensor([[1, 999, 1, -1]]),
        torch.tensor([[True, False, True, True]]),
    )
    expected = torch.tensor([[0, -2 / math.e, 0, 0]], dtype=torch.float64)
    torch.testing.assert_close(result, expected)
    result.sum().backward()
    # dV/dr = -V * (1/gamma_y + 1/r), hence dV/dr = 2/e at r = 2.
    expected_gradient = torch.zeros_like(spacetime)
    expected_gradient[0, 0, 1] = -2 / math.e
    expected_gradient[0, 2, 1] = 2 / math.e
    torch.testing.assert_close(spacetime.grad, expected_gradient)


def test_coincident_particles_diverge_and_zero_strength_disables_interaction():
    spacetime = torch.zeros(1, 2, 4, dtype=torch.float64, requires_grad=True)
    clusters = torch.zeros(1, 2, dtype=torch.int64)
    mask = torch.ones(1, 2, dtype=torch.bool)
    result = YukawaEnergyReward(v0=-1, gamma_y=1)(
        {"spacetime": spacetime}, clusters, mask
    )
    assert torch.isneginf(result[0, 0])
    assert result[0, 1] == 0

    result = YukawaEnergyReward(v0=0, gamma_y=1)(
        {"spacetime": spacetime}, clusters, mask
    )
    torch.testing.assert_close(result, torch.zeros(1, 2, dtype=torch.float64))
    result.sum().backward()
    torch.testing.assert_close(spacetime.grad, torch.zeros_like(spacetime))


@pytest.mark.parametrize("n_particles", [0, 3])
def test_empty_events_return_zero(n_particles):
    nucleons = {"spacetime": torch.full((2, n_particles, 4), float("nan"))}
    result = YukawaEnergyReward(v0=-1, gamma_y=1)(
        nucleons,
        torch.full((2, n_particles), -1, dtype=torch.int64),
        torch.zeros(2, n_particles, dtype=torch.bool),
    )
    torch.testing.assert_close(result, torch.zeros(2, n_particles))


@pytest.mark.parametrize("gamma_y", [0, -1, float("nan"), float("inf")])
def test_range_must_be_finite_and_positive(gamma_y):
    with pytest.raises(ValueError, match="gamma_y"):
        YukawaEnergyReward(v0=-1, gamma_y=gamma_y)


@pytest.mark.parametrize("v0", [float("nan"), float("inf"), -float("inf")])
def test_strength_must_be_finite(v0):
    with pytest.raises(ValueError, match="v0"):
        YukawaEnergyReward(v0=v0, gamma_y=1)
