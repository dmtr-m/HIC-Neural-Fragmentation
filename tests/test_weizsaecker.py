import math

import pytest
import torch

from rewards.weizsaecker import WeizsaeckerEnergyReward


def make_reward(**kwargs):
    # Isolate terms without adopting a production coefficient preset.
    coefficients = dict(a_v=0, a_s=0, a_c=0, a_a=0, a_p=0)
    coefficients.update(kwargs)
    return WeizsaeckerEnergyReward(**coefficients)


def nucleons_for(charge, dtype=torch.float64):
    charge = torch.as_tensor(charge)
    return {"charge": charge, "momenta": torch.zeros(*charge.shape, 4, dtype=dtype)}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "coefficient,expected_energy",
    [
        ("a_v", -8.0),
        ("a_s", 4.0),
        ("a_c", 3.0),  # Z(Z-1)/A**(1/3) = 3*2/2.
        ("a_a", 0.5),  # (A-2Z)**2/A = 4/8.
        ("a_p", 1 / math.sqrt(8)),  # Odd-odd composition reduces binding.
    ],
)
def test_individual_terms_for_a8_z3(dtype, coefficient, expected_energy):
    nucleons = nucleons_for([[1, 1, 1, 0, 0, 0, 0, 0]], dtype)
    result = make_reward(**{coefficient: 1})(
        nucleons,
        torch.zeros(1, 8, dtype=torch.int64),
        torch.ones(1, 8, dtype=torch.bool),
    )
    expected = torch.zeros(1, 8, dtype=dtype)
    expected[0, 0] = expected_energy
    torch.testing.assert_close(result, expected)
    assert result.dtype == dtype


@pytest.mark.parametrize(
    "a,z,energy_sign", [(8, 4, -1), (8, 3, 1), (7, 3, 0), (7, 4, 0)]
)
def test_pairing_parities(a, z, energy_sign):
    nucleons = nucleons_for([[1] * z + [0] * (a - z)])
    result = make_reward(a_p=2)(
        nucleons,
        torch.zeros(1, a, dtype=torch.int64),
        torch.ones(1, a, dtype=torch.bool),
    )
    assert result[0, 0].item() == pytest.approx(energy_sign * 2 / math.sqrt(a))


@pytest.mark.parametrize("per_nucleon", [False, True])
def test_interleaved_fragments_and_events_match_reference_values(per_nucleon):
    # A=8,Z=4 and A=8,Z=3, then the same IDs with the compositions swapped.
    charge = torch.zeros(2, 17, dtype=torch.int64)
    charge[0, [0, 2, 4, 6, 1, 3, 5, 16]] = 1
    charge[1, [0, 2, 4, 1, 3, 5, 7, 16]] = 1
    nucleons = nucleons_for(charge)
    clusters = torch.tensor([[0, 10] * 8 + [16]]).expand(2, -1)
    # Illustrative coefficients in GeV. Reference energies in MeV are
    # -55.569087296526 and -38.200912703474 for the stated formula.
    coefficients = dict(a_v=0.016, a_s=0.018, a_c=0.00072, a_a=0.0235, a_p=0.011)
    result = make_reward(**coefficients, per_nucleon=per_nucleon)(
        nucleons, clusters, torch.ones(2, 17, dtype=torch.bool)
    )
    expected = torch.zeros(2, 17, dtype=torch.float64)
    expected[0, 0] = expected[1, 10] = -0.055569087296526
    expected[0, 10] = expected[1, 0] = -0.038200912703474
    if per_nucleon:
        expected /= 8
    torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-15)


def test_per_nucleon_normalization_uses_each_fragments_own_size():
    nucleons = nucleons_for([[1, 1, 0, 0, 0, 1]])
    clusters = torch.tensor([[0, 2, 0, 2, 2, 5]])
    mask = torch.ones(1, 6, dtype=torch.bool)
    total = make_reward(a_v=1)(nucleons, clusters, mask)
    normalized = make_reward(a_v=1, per_nucleon=True)(nucleons, clusters, mask)
    torch.testing.assert_close(
        total, torch.tensor([[-2, 0, -3, 0, 0, 0]], dtype=torch.float64)
    )
    torch.testing.assert_close(
        normalized, torch.tensor([[-1, 0, -1, 0, 0, 0]], dtype=torch.float64)
    )


def test_masked_nan_charge_and_unassigned_particles_are_excluded():
    nucleons = nucleons_for([[1, float("nan"), 0, float("nan"), 1]])
    result = make_reward(a_v=2, a_p=4)(
        nucleons,
        torch.tensor([[1, 999, 1, -1, 4]]),
        torch.tensor([[True, False, True, True, True]]),
    )
    expected = torch.zeros(1, 5, dtype=torch.float64)
    expected[0, 1] = -(4 - 4 / math.sqrt(2))
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("per_nucleon", [False, True])
@pytest.mark.parametrize("n_particles", [0, 3])
def test_empty_events_return_finite_zeros(per_nucleon, n_particles):
    nucleons = nucleons_for(torch.full((2, n_particles), float("nan")))
    result = make_reward(a_v=1, a_s=2, a_c=3, a_a=4, a_p=5, per_nucleon=per_nucleon)(
        nucleons,
        torch.full((2, n_particles), -1, dtype=torch.int64),
        torch.zeros(2, n_particles, dtype=torch.bool),
    )
    torch.testing.assert_close(result, torch.zeros(2, n_particles, dtype=torch.float64))


def test_proton_and_neutron_singletons_are_free_and_negative_binding_is_retained():
    nucleons = nucleons_for([[1, 0, 0, 0]])
    result = make_reward(a_a=1)(
        nucleons, torch.tensor([[0, 1, 2, 2]]), torch.ones(1, 4, dtype=torch.bool)
    )
    # Two neutrons: B=-2, hence E_ref=+2. The reference is not clipped to zero.
    torch.testing.assert_close(
        result, torch.tensor([[0, 0, 2, 0]], dtype=torch.float64)
    )


def test_reference_is_independent_of_momenta_and_positions():
    nucleons = nucleons_for([[1, 0]])
    nucleons["momenta"].fill_(float("nan")).requires_grad_()
    nucleons["spacetime"] = torch.full_like(nucleons["momenta"], float("nan"))
    result = make_reward(a_v=1)(
        nucleons,
        torch.zeros(1, 2, dtype=torch.int64),
        torch.ones(1, 2, dtype=torch.bool),
    )
    torch.testing.assert_close(result, torch.tensor([[-2, 0]], dtype=torch.float64))
    assert not result.requires_grad


@pytest.mark.parametrize("per_nucleon", [False, True])
def test_gev_and_mev_coefficients_give_equivalent_energies(per_nucleon):
    coefficients = dict(a_v=0.016, a_s=0.018, a_c=0.00072, a_a=0.0235, a_p=0.011)
    nucleons = nucleons_for([[1, 1, 1, 0, 0, 0, 0, 0]])
    clusters, mask = torch.zeros(1, 8, dtype=torch.int64), torch.ones(
        1, 8, dtype=torch.bool
    )
    gev = make_reward(**coefficients, per_nucleon=per_nucleon)(nucleons, clusters, mask)
    mev = make_reward(
        **{k: 1000 * v for k, v in coefficients.items()}, per_nucleon=per_nucleon
    )(nucleons, clusters, mask)
    torch.testing.assert_close(mev / 1000, gev, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize(
    "parameter,value", [("a_v", -1), ("a_s", float("nan")), ("a_p", float("inf"))]
)
def test_invalid_coefficients_raise(parameter, value):
    with pytest.raises(ValueError, match=parameter):
        make_reward(**{parameter: value})
