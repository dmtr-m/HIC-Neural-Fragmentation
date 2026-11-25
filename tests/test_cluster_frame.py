import pytest
import torch

from physics.cluster_frame import cluster_beta, cluster_rest_frame
from physics.lorentz_boost import lorentz_boost


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_independent_cluster_frames_and_singleton(dtype):
    # The same IDs in different events must not combine their momenta.
    momenta = torch.tensor(
        [
            [[6.25, 3.75, 0.0, 0.0], [6.25, 3.75, 0.0, 0.0], [6.25, 0.0, -3.75, 0.0]],
            [[6.25, 0.0, -3.75, 0.0], [6.25, 0.0, -3.75, 0.0], [6.25, 3.75, 0.0, 0.0]],
        ],
        dtype=dtype,
    )
    # IDs need not be contiguous; each event has a pair and a singleton.
    cluster_ids = torch.tensor([[0, 0, 2], [0, 0, 2]])
    mask = torch.ones(2, 3, dtype=torch.bool)
    positions = torch.tensor([1.0, 2.0, 3.0], dtype=dtype).expand(2, 3, -1)
    expected_beta = torch.tensor(
        [
            [[0.6, 0.0, 0.0], [0.6, 0.0, 0.0], [0.0, -0.6, 0.0]],
            [[0.0, -0.6, 0.0], [0.0, -0.6, 0.0], [0.6, 0.0, 0.0]],
        ],
        dtype=dtype,
    )
    torch.testing.assert_close(cluster_beta(momenta, cluster_ids, mask), expected_beta)
    rest_momenta, rest_spacetime = cluster_rest_frame(
        momenta, positions, cluster_ids, mask
    )

    expected_momenta = torch.tensor([5.0, 0.0, 0.0, 0.0], dtype=dtype)
    expected_spacetime = torch.tensor(
        [
            [[-0.75, 1.25, 2.0, 3.0], [-0.75, 1.25, 2.0, 3.0], [1.5, 1.0, 2.5, 3.0]],
            [[1.5, 1.0, 2.5, 3.0], [1.5, 1.0, 2.5, 3.0], [-0.75, 1.25, 2.0, 3.0]],
        ],
        dtype=dtype,
    )
    torch.testing.assert_close(rest_momenta, expected_momenta.expand_as(rest_momenta))
    torch.testing.assert_close(rest_spacetime, expected_spacetime)
    assert rest_momenta.dtype == rest_spacetime.dtype == dtype


def test_rest_momentum_sums_vanish_for_interleaved_clusters():
    momenta = torch.tensor(
        [
            [
                [2.0, 0.3, 0.1, 0.4],
                [3.0, -0.4, 0.2, 0.1],
                [4.0, 1.0, 0.0, 0.2],
                [2.0, 0.1, 0.2, 0.4],
            ]
        ],
        dtype=torch.float64,
    )
    positions = torch.arange(12, dtype=torch.float64).reshape(1, 4, 3)
    cluster_ids = torch.tensor([[1, 0, 1, 0]])
    mask = torch.ones(1, 4, dtype=torch.bool)
    rest_momenta, rest_spacetime = cluster_rest_frame(
        momenta, positions, cluster_ids, mask
    )

    for cluster_id in (0, 1):
        selected = cluster_ids[0] == cluster_id
        total = momenta[0, selected].sum(dim=0)
        beta = total[1:] / total[0]
        torch.testing.assert_close(
            rest_momenta[0, selected, 1:].sum(dim=0),
            torch.zeros(3, dtype=torch.float64),
            atol=1e-14,
            rtol=0,
        )
        # Inverse boosts recover the original momenta and t = 0 snapshot.
        torch.testing.assert_close(
            lorentz_boost(rest_momenta[0, selected], -beta), momenta[0, selected]
        )
        recovered = lorentz_boost(rest_spacetime[0, selected], -beta)
        torch.testing.assert_close(
            recovered[:, 0], torch.zeros(2, dtype=torch.float64), atol=1e-14, rtol=0
        )
        torch.testing.assert_close(recovered[:, 1:], positions[0, selected])


def test_padding_and_unassigned_particles_are_ignored_even_with_nan_values():
    momenta = torch.tensor(
        [[[6.25, 3.75, 0.0, 0.0], [float("nan")] * 4, [float("nan")] * 4]],
        dtype=torch.float64,
    )
    positions = torch.tensor(
        [[[1.0, 2.0, 3.0], [float("nan")] * 3, [float("nan")] * 3]], dtype=torch.float64
    )
    cluster_ids = torch.tensor([[0, 999, -1]])
    mask = torch.tensor([[True, False, True]])
    beta = cluster_beta(momenta, cluster_ids, mask)
    rest_momenta, rest_spacetime = cluster_rest_frame(
        momenta, positions, cluster_ids, mask
    )
    torch.testing.assert_close(
        beta[0, 0], torch.tensor([0.6, 0.0, 0.0], dtype=torch.float64)
    )
    torch.testing.assert_close(
        rest_momenta[0, 0], torch.tensor([5.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    )
    torch.testing.assert_close(
        rest_spacetime[0, 0], torch.tensor([-0.75, 1.25, 2.0, 3.0], dtype=torch.float64)
    )
    for output in (beta, rest_momenta, rest_spacetime):
        assert torch.isfinite(output).all()
        torch.testing.assert_close(output[:, 1:], torch.zeros_like(output[:, 1:]))


@pytest.mark.parametrize("n_particles", [0, 3])
def test_empty_events_are_finite_and_zero(n_particles):
    momenta = torch.full((2, n_particles, 4), float("nan"))
    positions = torch.full((2, n_particles, 3), float("nan"))
    cluster_ids = torch.full((2, n_particles), -1, dtype=torch.int64)
    mask = torch.zeros(2, n_particles, dtype=torch.bool)
    beta = cluster_beta(momenta, cluster_ids, mask)
    rest_momenta, rest_spacetime = cluster_rest_frame(
        momenta, positions, cluster_ids, mask
    )
    assert beta.shape == (2, n_particles, 3)
    assert rest_momenta.shape == rest_spacetime.shape == (2, n_particles, 4)
    for output in (beta, rest_momenta, rest_spacetime):
        torch.testing.assert_close(output, torch.zeros_like(output))


def test_gradients_include_cluster_velocity_dependence():
    momenta = torch.tensor(
        [[[2.0, 0.3, 0.1, 0.4], [3.0, -0.4, 0.2, 0.1], [4.0, 1.0, 0.0, 0.2]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    positions = torch.arange(9, dtype=torch.float64).reshape(1, 3, 3).requires_grad_()
    cluster_ids = torch.tensor([[0, 2, 0]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    assert torch.autograd.gradcheck(
        lambda p, r: cluster_rest_frame(p, r, cluster_ids, mask), (momenta, positions)
    )
