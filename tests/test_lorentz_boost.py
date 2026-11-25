import pytest
import torch

from physics.lorentz_boost import LorentzBoost, boost_phase_space, lorentz_boost


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_zero_velocity_is_identity(dtype):
    vectors = torch.arange(24, dtype=dtype).reshape(2, 3, 4)
    boosted = LorentzBoost()(vectors, torch.zeros(3, dtype=dtype))
    assert boosted.dtype == dtype
    torch.testing.assert_close(boosted, vectors, rtol=0, atol=0)


def test_known_longitudinal_boost():
    vector = torch.tensor([10.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    beta = torch.tensor([0.6, 0.0, 0.0], dtype=torch.float64)
    # gamma = 1.25: E' = 1.25 * (10 - 0.6 * 2), px' = 1.25 * (2 - 0.6 * 10).
    expected = torch.tensor([11.0, -5.0, 3.0, 4.0], dtype=torch.float64)
    torch.testing.assert_close(lorentz_boost(vector, beta), expected)


def test_common_time_positions_become_nonsimultaneous():
    points = torch.tensor(
        [[0.0, -1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]], dtype=torch.float64
    )
    beta = torch.tensor([0.6, 0.0, 0.0], dtype=torch.float64)
    expected = torch.tensor(
        [[0.75, -1.25, 2.0, 3.0], [-0.75, 1.25, 2.0, 3.0]], dtype=torch.float64
    )
    torch.testing.assert_close(lorentz_boost(points, beta), expected)


def test_phase_space_shares_velocity_between_momenta_and_positions():
    momenta = torch.tensor(
        [[[6.25, 3.75, 0.0, 0.0]], [[6.25, 0.0, -3.75, 0.0]]], dtype=torch.float64
    ).expand(-1, 2, -1)
    positions = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64).expand(2, 2, -1)
    beta = torch.tensor([[[0.6, 0.0, 0.0]], [[0.0, -0.6, 0.0]]], dtype=torch.float64)
    rest_momenta, rest_spacetime = boost_phase_space(momenta, positions, beta)

    expected_momenta = torch.tensor([5.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    expected_spacetime = torch.tensor(
        [[[-0.75, 1.25, 2.0, 3.0]], [[1.5, 1.0, 2.5, 3.0]]], dtype=torch.float64
    )
    torch.testing.assert_close(rest_momenta, expected_momenta.expand_as(rest_momenta))
    torch.testing.assert_close(
        rest_spacetime, expected_spacetime.expand_as(rest_spacetime)
    )


def test_batched_oblique_boost_preserves_interval_and_has_inverse():
    generator = torch.Generator().manual_seed(0)
    vectors = torch.randn(2, 5, 4, generator=generator, dtype=torch.float64)
    beta = torch.tensor([[[0.2, -0.3, 0.4]], [[-0.1, 0.2, 0.05]]], dtype=torch.float64)
    boosted = lorentz_boost(vectors, beta)
    interval = vectors[..., 0].square() - vectors[..., 1:].square().sum(dim=-1)
    boosted_interval = boosted[..., 0].square() - boosted[..., 1:].square().sum(dim=-1)
    torch.testing.assert_close(boosted_interval, interval)
    torch.testing.assert_close(lorentz_boost(boosted, -beta), vectors)


def test_fragment_rest_frame_has_zero_total_momentum():
    momenta = torch.tensor(
        [
            [[0.4, 0.2, 1.5], [-0.1, 0.3, 2.0], [0.2, -0.1, 1.0]],
            [[-0.3, 0.5, -1.0], [0.2, 0.1, -0.4], [-0.1, -0.2, -0.8]],
        ],
        dtype=torch.float64,
    )
    masses = torch.tensor([0.938272, 0.939565, 0.938272], dtype=torch.float64)
    energies = torch.sqrt(momenta.square().sum(dim=-1) + masses.square())
    vectors = torch.cat((energies.unsqueeze(-1), momenta), dim=-1)
    total = vectors.sum(dim=1)
    beta = total[:, 1:] / total[:, :1]

    # Each nucleon can gather its own fragment's velocity before a single call.
    boosted = lorentz_boost(vectors, beta[:, None, :].expand_as(momenta))
    torch.testing.assert_close(
        boosted[..., 1:].sum(dim=1), torch.zeros_like(total[:, 1:]), atol=1e-14, rtol=0
    )
    invariant_mass = torch.sqrt(
        total[:, 0].square() - total[:, 1:].square().sum(dim=-1)
    )
    torch.testing.assert_close(boosted[..., 0].sum(dim=1), invariant_mass)
    mass_squared = boosted[..., 0].square() - boosted[..., 1:].square().sum(dim=-1)
    torch.testing.assert_close(mass_squared, masses.square().expand_as(energies))


@pytest.mark.parametrize("velocity", [(0.0, 0.0, 0.0), (0.2, -0.1, 0.3)])
def test_gradients_including_at_zero_velocity(velocity):
    vectors = torch.tensor(
        [[2.0, 0.1, 0.2, 0.3], [3.0, -0.4, 0.5, -0.6]],
        dtype=torch.float64,
        requires_grad=True,
    )
    beta = torch.tensor(velocity, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lorentz_boost, (vectors, beta))


@pytest.mark.parametrize("shape", [(), (3,), (2, 5)])
def test_invalid_four_vector_shape_raises(shape):
    with pytest.raises(ValueError, match="four_vectors"):
        lorentz_boost(torch.zeros(shape), torch.zeros(3))


@pytest.mark.parametrize("shape", [(), (4,), (2, 2)])
def test_invalid_velocity_shape_raises(shape):
    with pytest.raises(ValueError, match="beta"):
        lorentz_boost(torch.zeros(4), torch.zeros(shape))


@pytest.mark.parametrize("integer_input", ["vectors", "beta"])
def test_integer_inputs_raise(integer_input):
    vectors = torch.zeros(
        4, dtype=torch.int64 if integer_input == "vectors" else torch.float64
    )
    beta = torch.zeros(
        3, dtype=torch.int64 if integer_input == "beta" else torch.float64
    )
    with pytest.raises(TypeError, match="floating point"):
        lorentz_boost(vectors, beta)
