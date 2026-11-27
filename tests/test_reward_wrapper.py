import math
from unittest.mock import patch

import pytest
import torch

from rewards.coulomb import CoulombEnergyReward
from rewards.kinetic_energy import KineticEnergyReward
from rewards.skyrme2 import Skyrme2EnergyReward
from rewards.skyrme3 import Skyrme3EnergyReward
from rewards.weizsaecker import WeizsaeckerEnergyReward
from rewards.wrapper import RewardWrapper
from rewards.yukawa import YukawaEnergyReward

INDICES = dict(
    momentum_indices=(4, 7, 1), position_indices=(2, 8, 5), mass_index=3, charge_index=6
)


def make_wrapper(scale=1.0, terms=None, **kwargs):
    # Illustrative coefficients only; no calibrated production preset.
    config = dict(
        **INDICES,
        energy_terms=terms
        if terms is not None
        else {
            "kinetic": KineticEnergyReward(),
            "coulomb": CoulombEnergyReward(e_squared=0.00144 * scale),
            "yukawa": YukawaEnergyReward(v0=-0.02 * scale, gamma_y=1.4),
            "skyrme2": Skyrme2EnergyReward(t1=-1.0 * scale, alpha=0.25),
            "skyrme3": Skyrme3EnergyReward(t_gamma=2.0 * scale, alpha=0.25, gamma=1.46),
        },
        weizsaecker=WeizsaeckerEnergyReward(
            a_v=0.016 * scale,
            a_s=0.018 * scale,
            a_c=0.00072 * scale,
            a_a=0.0235 * scale,
            a_p=0.011 * scale,
        ),
        regularization_coefficient=0.4,
    )
    config.update(kwargs)
    return RewardWrapper(**config)


def pack(momentum, positions, mass, charge):
    # Shuffled columns plus two unused NaN columns, one standing for stored E.
    events = torch.full((*mass.shape, 10), float("nan"), dtype=momentum.dtype)
    events[..., list(INDICES["momentum_indices"])] = momentum
    events[..., list(INDICES["position_indices"])] = positions
    events[..., INDICES["mass_index"]] = mass
    events[..., INDICES["charge_index"]] = charge
    return events


def moving_pair(dtype=torch.float64, scale=1.0, longitudinal_positions=False):
    # Opposite rest-frame momenta, followed by a lab boost beta_z=0.6.
    rest_energy = math.sqrt(0.938**2 + 0.1**2)
    momentum = torch.tensor(
        [[[0.1, 0, 0.75 * rest_energy], [-0.1, 0, 0.75 * rest_energy]]], dtype=dtype
    )
    positions = torch.tensor([[[0, 0, 0], [2, 0, 0]]], dtype=dtype)
    if longitudinal_positions:
        momentum[..., 0] = 0
        momentum[..., 2] = torch.tensor(
            [1.25 * (0.1 + 0.6 * rest_energy), 1.25 * (-0.1 + 0.6 * rest_energy)],
            dtype=dtype,
        )
        positions[..., 0] = 0
        positions[..., 2] = torch.tensor([0, 2], dtype=dtype)
    return pack(
        momentum * scale,
        positions,
        torch.full((1, 2), 0.938 * scale, dtype=dtype),
        torch.ones(1, 2, dtype=dtype),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("coefficient", [0.0, 0.4])
def test_full_score_matches_analytic_moving_pair(dtype, coefficient):
    wrapper = make_wrapper(regularization_coefficient=coefficient)
    reward = wrapper(moving_pair(dtype), torch.zeros(1, 2, dtype=torch.int64))
    rho = (0.25 / math.pi) ** 1.5 * math.exp(-1)
    physical = (
        2 * (math.sqrt(0.938**2 + 0.1**2) - 0.938)
        + 0.00144 / 2
        - 0.02 * math.exp(-2 / 1.4) / 2
        - rho
        + 4 / 2.46**2.5 * rho**1.46
    )
    # A=2,Z=2 has even-even pairing. W=-B, so its reward contribution is +lambda*B.
    binding = (
        0.032
        - 0.018 * 2 ** (2 / 3)
        - 0.00072 * 2 / 2 ** (1 / 3)
        - 0.047
        + 0.011 / math.sqrt(2)
    )
    expected = torch.tensor([-physical + coefficient * binding], dtype=dtype)
    # Reconstructing, boosting, and subtracting m in float32 loses a few
    # mass-scale ulps in T. Use an absolute tolerance of 0.5 keV here.
    tolerance = (
        dict(rtol=1e-5, atol=5e-7)
        if dtype == torch.float32
        else dict(rtol=1e-11, atol=1e-13)
    )
    torch.testing.assert_close(reward, expected, **tolerance)
    assert reward.shape == (1,) and reward.dtype == dtype


def test_two_unequal_fragments_and_event_local_ids():
    mass = torch.full((2, 50), 0.938, dtype=torch.float64)
    charge = torch.zeros_like(mass)
    charge[:, :5] = 1
    charge[:, 10:34] = 1
    positions = torch.zeros(2, 50, 3, dtype=torch.float64)
    positions[..., 0] = torch.arange(50)
    events = pack(torch.zeros_like(positions), positions, mass, charge)
    clusters = torch.tensor([[0] * 10 + [7] * 40, [0] * 50])
    wrapper = make_wrapper(
        terms={"kinetic": KineticEnergyReward()},
        regularization_coefficient=1,
    )
    # Decimal scalar references for (10,5)+(40,24), and for (50,29).
    expected = torch.tensor(
        [0.343686822222616464, 0.365371068051243386], dtype=torch.float64
    )
    torch.testing.assert_close(
        wrapper(events, clusters), expected, rtol=1e-12, atol=1e-14
    )


@pytest.mark.parametrize("with_mask", [False, True])
def test_nan_padding_unassigned_rows_and_singletons_have_zero_contribution_and_gradient(
    with_mask,
):
    wrapper = make_wrapper()
    pair = moving_pair()
    events = torch.full((1, 5, 10), float("nan"), dtype=torch.float64)
    events[0, [0, 2]] = pair[0]
    events[0, 4] = pair[0, 0]  # A moving singleton must have zero internal energy.
    events.requires_grad_()
    clusters = torch.tensor([[0, 999 if with_mask else -1, 0, -1, 4]])
    mask = torch.tensor([[True, False, True, True, True]]) if with_mask else None
    result = wrapper(events, clusters, mask)
    expected = wrapper(pair, torch.zeros(1, 2, dtype=torch.int64))
    torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-14)
    result.sum().backward()
    assert torch.isfinite(events.grad).all()
    torch.testing.assert_close(
        events.grad[0, [1, 3]], torch.zeros(2, 10, dtype=torch.float64)
    )
    torch.testing.assert_close(
        events.grad[..., [0, 9]], torch.zeros(1, 5, 2, dtype=torch.float64)
    )


def test_longitudinal_boost_uses_frozen_positions_without_propagation():
    wrapper = make_wrapper(
        terms={
            "kinetic": KineticEnergyReward(),
            "coulomb": CoulombEnergyReward(e_squared=0.00144),
        },
        regularization_coefficient=0,
    )
    result = wrapper(
        moving_pair(longitudinal_positions=True), torch.zeros(1, 2, dtype=torch.int64)
    )
    # The input separation 2 along beta becomes 2.5. Boosted times differ,
    # but the frozen snapshot uses these positions directly at assumed t*=0.
    expected = -2 * (math.sqrt(0.938**2 + 0.1**2) - 0.938) - 0.00144 / 2.5
    torch.testing.assert_close(result, torch.tensor([expected], dtype=torch.float64))


def test_configured_column_permutation_does_not_change_reward():
    events = moving_pair()
    permutation = [5, 3, 8, 0, 9, 2, 7, 1, 6, 4]
    inverse = {old: new for new, old in enumerate(permutation)}
    config = dict(
        momentum_indices=tuple(inverse[i] for i in INDICES["momentum_indices"]),
        position_indices=tuple(inverse[i] for i in INDICES["position_indices"]),
        mass_index=inverse[INDICES["mass_index"]],
        charge_index=inverse[INDICES["charge_index"]],
    )
    clusters = torch.zeros(1, 2, dtype=torch.int64)
    torch.testing.assert_close(
        make_wrapper(**config)(events[..., permutation], clusters),
        make_wrapper()(events, clusters),
    )


@pytest.mark.parametrize("n_particles", [0, 3])
def test_empty_events_return_zero(n_particles):
    events = torch.full((2, n_particles, 10), float("nan"))
    clusters = torch.full((2, n_particles), -1, dtype=torch.int64)
    torch.testing.assert_close(make_wrapper()(events, clusters), torch.zeros(2))


def test_gradients_through_momentum_positions_mass_and_frame_preparation():
    momentum = torch.tensor(
        [[[0.1, 0.02, 0.03], [-0.05, 0.04, -0.02]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    positions = torch.tensor(
        [[[0, 0, 0], [1.5, 0.3, 0.2]]], dtype=torch.float64, requires_grad=True
    )
    mass = torch.full((1, 2), 0.938, dtype=torch.float64, requires_grad=True)
    charge = torch.tensor([[1, 0]], dtype=torch.float64)
    clusters = torch.zeros(1, 2, dtype=torch.int64)
    wrapper = make_wrapper()
    assert torch.autograd.gradcheck(
        lambda p, x, m: wrapper(pack(p, x, m, charge), clusters),
        (momentum, positions, mass),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_mev_gev_conversion_preserves_full_reward(dtype):
    clusters = torch.zeros(1, 2, dtype=torch.int64)
    gev = make_wrapper()(moving_pair(dtype), clusters)
    mev = make_wrapper(scale=1000)(moving_pair(dtype, scale=1000), clusters)
    tolerance = (
        dict(rtol=2e-5, atol=5e-7)
        if dtype == torch.float32
        else dict(rtol=1e-11, atol=1e-13)
    )
    torch.testing.assert_close(mev / 1000, gev, **tolerance)


def test_zero_regularization_skips_reference_evaluation():
    wrapper = make_wrapper(regularization_coefficient=0)
    with patch.object(
        wrapper.weizsaecker, "forward", side_effect=AssertionError("disabled")
    ):
        assert torch.isfinite(
            wrapper(moving_pair(), torch.zeros(1, 2, dtype=torch.int64))
        ).all()


@pytest.mark.parametrize(
    "config",
    [
        dict(momentum_indices=(0, 1)),
        dict(charge_index=3),
        dict(regularization_coefficient=-1),
        dict(regularization_coefficient=float("nan")),
    ],
)
def test_invalid_configuration_raises(config):
    with pytest.raises(ValueError):
        make_wrapper(**config)


def test_half_precision_is_rejected_and_feature_bounds_are_checked():
    wrapper, clusters = make_wrapper(), torch.zeros(1, 2, dtype=torch.int64)
    with pytest.raises(TypeError, match="float32 or float64"):
        wrapper(moving_pair().half(), clusters)
    with pytest.raises(ValueError, match="feature index"):
        wrapper(moving_pair()[..., :5], clusters)


def test_weizsaecker_cannot_be_included_twice():
    reference = make_wrapper().weizsaecker
    with pytest.raises(ValueError, match="separately"):
        make_wrapper(terms={"reference": reference})
