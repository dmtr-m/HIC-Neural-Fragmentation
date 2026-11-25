import pytest
import torch

from rewards.coulomb import CoulombEnergyReward


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_each_pair_is_counted_once_and_events_are_independent(dtype):
    spacetime = torch.tensor(
        [[[0, 0, 0, 0], [0, 2, 0, 0], [0, 4, 0, 0]]], dtype=dtype
    ).expand(2, -1, -1)
    charge = torch.tensor([[1, 1, 1], [1, 0, 1]])
    clusters = torch.ones(2, 3, dtype=torch.int64)
    mask = torch.ones(2, 3, dtype=torch.bool)
    result = CoulombEnergyReward(e_squared=2)(
        {"spacetime": spacetime, "charge": charge}, clusters, mask
    )
    # Event 0: 2/2 + 2/4 + 2/2. Event 1: only the two protons contribute.
    torch.testing.assert_close(
        result, torch.tensor([[0, 2.5, 0], [0, 0.5, 0]], dtype=dtype)
    )
    assert result.dtype == dtype


def test_no_interactions_between_fragments_or_with_self():
    spacetime = torch.tensor(
        [[[0, 0, 0, 0], [0, 2, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0]]], dtype=torch.float64
    )
    clusters = torch.tensor([[0, 2, 0, 3]])
    result = CoulombEnergyReward(e_squared=3)(
        {"spacetime": spacetime, "charge": torch.ones(1, 4)},
        clusters,
        torch.ones(1, 4, dtype=torch.bool),
    )
    torch.testing.assert_close(
        result, torch.tensor([[1, 0, 0, 0]], dtype=torch.float64)
    )


def test_position_gradients_and_nan_padding():
    spacetime = torch.tensor(
        [[[0, 0, 0, 0], [float("nan")] * 4, [0, 2, 0, 0], [float("nan")] * 4]],
        dtype=torch.float64,
        requires_grad=True,
    )
    nucleons = {
        "spacetime": spacetime,
        "charge": torch.tensor(
            [[1, float("nan"), 1, float("nan")]], dtype=torch.float64
        ),
    }
    clusters = torch.tensor([[1, 999, 1, -1]])
    mask = torch.tensor([[True, False, True, True]])
    result = CoulombEnergyReward(e_squared=2)(nucleons, clusters, mask)
    torch.testing.assert_close(
        result, torch.tensor([[0, 1, 0, 0]], dtype=torch.float64)
    )
    result.sum().backward()
    expected_gradient = torch.zeros_like(spacetime)
    expected_gradient[0, 0, 1] = 0.5
    expected_gradient[0, 2, 1] = -0.5
    torch.testing.assert_close(spacetime.grad, expected_gradient)


def test_coincident_neutral_pairs_are_zero_but_charged_pairs_diverge():
    spacetime = torch.zeros(1, 2, 4, dtype=torch.float64)
    clusters = torch.zeros(1, 2, dtype=torch.int64)
    mask = torch.ones(1, 2, dtype=torch.bool)
    reward = CoulombEnergyReward(e_squared=1)
    for charge in ([[0, 0]], [[1, 0]]):
        result = reward(
            {"spacetime": spacetime, "charge": torch.tensor(charge)}, clusters, mask
        )
        torch.testing.assert_close(result, torch.zeros(1, 2, dtype=torch.float64))
    result = reward(
        {"spacetime": spacetime, "charge": torch.ones(1, 2)}, clusters, mask
    )
    assert torch.isposinf(result[0, 0])
    assert result[0, 1] == 0


@pytest.mark.parametrize("n_particles", [0, 3])
def test_empty_events_return_zero(n_particles):
    nucleons = {
        "spacetime": torch.full((2, n_particles, 4), float("nan")),
        "charge": torch.full((2, n_particles), float("nan")),
    }
    clusters = torch.full((2, n_particles), -1, dtype=torch.int64)
    mask = torch.zeros(2, n_particles, dtype=torch.bool)
    result = CoulombEnergyReward(e_squared=1)(nucleons, clusters, mask)
    torch.testing.assert_close(result, torch.zeros(2, n_particles))


@pytest.mark.parametrize("coupling", [0, -1, float("nan"), float("inf")])
def test_coupling_must_be_finite_and_positive(coupling):
    with pytest.raises(ValueError, match="e_squared"):
        CoulombEnergyReward(e_squared=coupling)
