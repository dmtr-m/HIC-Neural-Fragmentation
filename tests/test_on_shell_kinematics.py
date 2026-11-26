import pytest
import torch

from physics.cluster_frame import prepare_cluster_rest_frame
from physics.kinematics import on_shell_four_momenta


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_constructed_energy_and_mass_shell(dtype):
    momentum = torch.tensor([[[0.3, 0.4, 0], [0, 0, 0]]], dtype=dtype)
    mass = torch.tensor([[1.2, 0.938]], dtype=dtype)
    result = on_shell_four_momenta(momentum, mass, torch.ones(1, 2, dtype=torch.bool))
    expected = torch.tensor([[[1.3, 0.3, 0.4, 0], [0.938, 0, 0, 0]]], dtype=dtype)
    torch.testing.assert_close(result, expected)
    invariant = result[..., 0].square() - result[..., 1:].square().sum(dim=-1)
    torch.testing.assert_close(invariant, mass.square())


def test_masked_nan_values_have_zero_output_and_finite_zero_gradients():
    momentum = torch.tensor(
        [[[0.3, 0.4, 0], [float("nan")] * 3]], dtype=torch.float64, requires_grad=True
    )
    mass = torch.tensor([[1.2, float("nan")]], dtype=torch.float64, requires_grad=True)
    result = on_shell_four_momenta(momentum, mass, torch.tensor([[True, False]]))
    torch.testing.assert_close(result[:, 1:], torch.zeros(1, 1, 4, dtype=torch.float64))
    result[..., 0].sum().backward()
    torch.testing.assert_close(
        momentum.grad,
        torch.tensor([[[0.3 / 1.3, 0.4 / 1.3, 0], [0, 0, 0]]], dtype=torch.float64),
    )
    torch.testing.assert_close(
        mass.grad, torch.tensor([[1.2 / 1.3, 0]], dtype=torch.float64)
    )


def test_frame_preparation_excludes_padding_and_unassigned_nan_inputs():
    momentum = torch.tensor(
        [[[0.3, 0.4, 0], [float("nan")] * 3, [float("nan")] * 3]],
        dtype=torch.float64,
        requires_grad=True,
    )
    positions = torch.tensor(
        [[[0, 0, 0], [float("nan")] * 3, [float("nan")] * 3]],
        dtype=torch.float64,
        requires_grad=True,
    )
    mass = torch.tensor(
        [[1.2, float("nan"), float("nan")]], dtype=torch.float64, requires_grad=True
    )
    p4, x4 = prepare_cluster_rest_frame(
        momentum,
        positions,
        mass,
        torch.tensor([[0, 999, -1]]),
        torch.tensor([[True, False, True]]),
    )
    torch.testing.assert_close(
        p4,
        torch.tensor(
            [[[1.2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]], dtype=torch.float64
        ),
    )
    torch.testing.assert_close(x4, torch.zeros_like(x4))
    (p4.sum() + x4.sum()).backward()
    for tensor in (momentum, positions, mass):
        assert torch.isfinite(tensor.grad).all()
        torch.testing.assert_close(
            tensor.grad[:, 1:], torch.zeros_like(tensor.grad[:, 1:])
        )


def test_preparation_gradients_include_on_shell_energy_and_cluster_velocity():
    momentum = torch.tensor(
        [[[0.1, -0.2, 0.3], [-0.2, 0.1, 0.4]]], dtype=torch.float64, requires_grad=True
    )
    positions = torch.arange(6, dtype=torch.float64).reshape(1, 2, 3).requires_grad_()
    mass = torch.tensor([[0.938, 0.94]], dtype=torch.float64, requires_grad=True)
    clusters = torch.zeros(1, 2, dtype=torch.int64)
    mask = torch.ones(1, 2, dtype=torch.bool)
    assert torch.autograd.gradcheck(
        lambda p, r, m: prepare_cluster_rest_frame(p, r, m, clusters, mask),
        (momentum, positions, mass),
    )


@pytest.mark.parametrize("n_particles", [0, 3])
def test_empty_events_return_zero(n_particles):
    p4, x4 = prepare_cluster_rest_frame(
        torch.full((2, n_particles, 3), float("nan")),
        torch.full((2, n_particles, 3), float("nan")),
        torch.full((2, n_particles), float("nan")),
        torch.full((2, n_particles), -1, dtype=torch.int64),
        torch.zeros(2, n_particles, dtype=torch.bool),
    )
    torch.testing.assert_close(p4, torch.zeros_like(p4))
    torch.testing.assert_close(x4, torch.zeros_like(x4))
