"""Dimensional checks across rewards using GeV/fm as the reference units."""

import math

import pytest
import torch

from physics.cluster_frame import cluster_rest_frame
from rewards.coulomb import CoulombEnergyReward
from rewards.kinetic_energy import KineticEnergyReward
from rewards.skyrme2 import Skyrme2EnergyReward
from rewards.skyrme3 import Skyrme3EnergyReward
from rewards.yukawa import YukawaEnergyReward

TERMS = ("kinetic", "coulomb", "yukawa", "skyrme2", "skyrme3")
POTENTIALS = TERMS[1:]
MEV_PER_GEV = 1000.0
GAMMA = 1.46


def prepared_nucleons(energy_scale=1.0, length_scale=1.0):
    """Two on-shell proton pairs, explicitly boosted from a moving frame.

    Numeric energy values are multiplied by energy_scale and length values by
    length_scale. All positions are transverse to the boost, so their initially
    common times stay common in each fragment frame. Sparse cluster IDs also
    check that unused output slots stay zero under unit conversions.
    """
    mass = torch.full((1, 4), 0.938, dtype=torch.float64) * energy_scale
    rest_momentum = (
        torch.tensor(
            [[[0.1, 0, 0], [0, 0.2, 0], [-0.1, 0, 0], [0, -0.2, 0]]],
            dtype=torch.float64,
        )
        * energy_scale
    )
    rest_energy = torch.sqrt(rest_momentum.square().sum(dim=-1) + mass.square())
    # Inverse longitudinal boost with beta = -0.6 and gamma = 1.25.
    laboratory = torch.cat((1.25 * rest_energy.unsqueeze(-1), rest_momentum), dim=-1)
    laboratory[..., 3] = 1.25 * 0.6 * rest_energy
    positions = (
        torch.tensor(
            [[[0, 0, 0], [0, 3, 0], [2, 0, 0], [0, 7, 0]]], dtype=torch.float64
        )
        * length_scale
    )
    clusters = torch.tensor([[0, 2, 0, 2]])
    mask = torch.ones(1, 4, dtype=torch.bool)
    p4, x4 = cluster_rest_frame(laboratory, positions, clusters, mask)
    return (
        {
            "momenta": p4,
            "spacetime": x4,
            "mass": mass,
            "charge": torch.ones(1, 4, dtype=torch.int64),
        },
        clusters,
        mask,
    )


def make_reward(term, energy_scale=1.0, length_scale=1.0):
    """Convert every dimensional coupling, including noninteger Skyrme powers.

    These illustrative coefficients test dimensions; they are not a calibrated
    equation-of-state preset. alpha and gamma_y retain their numeric values for
    a change of energy units alone, since the reference length unit remains fm.
    """
    if term == "kinetic":
        return KineticEnergyReward()
    if term == "coulomb":
        return CoulombEnergyReward(e_squared=0.00144 * energy_scale * length_scale)
    if term == "yukawa":
        return YukawaEnergyReward(
            v0=-0.02 * energy_scale * length_scale, gamma_y=1.4 * length_scale
        )
    if term == "skyrme2":
        return Skyrme2EnergyReward(
            t1=-1.0 * energy_scale * length_scale**3, alpha=0.25 / length_scale**2
        )
    if term == "skyrme3":
        return Skyrme3EnergyReward(
            t_gamma=2.0 * energy_scale * length_scale ** (3 * GAMMA),
            alpha=0.25 / length_scale**2,
            gamma=GAMMA,
        )
    raise ValueError(f"Unknown reward term: {term}")


@pytest.mark.parametrize("term", TERMS)
def test_mev_and_gev_evaluations_are_equivalent(term):
    nucleons_gev, clusters, mask = prepared_nucleons()
    nucleons_mev, _, _ = prepared_nucleons(energy_scale=MEV_PER_GEV)
    energy_gev = make_reward(term)(nucleons_gev, clusters, mask)
    energy_mev = make_reward(term, energy_scale=MEV_PER_GEV)(
        nucleons_mev, clusters, mask
    )
    torch.testing.assert_close(
        energy_mev / MEV_PER_GEV, energy_gev, rtol=1e-11, atol=1e-13
    )
    assert torch.count_nonzero(energy_gev) == 2


def test_combined_reward_has_the_same_value_after_energy_unit_conversion():
    nucleons_gev, clusters, mask = prepared_nucleons()
    nucleons_mev, _, _ = prepared_nucleons(energy_scale=MEV_PER_GEV)
    total_gev = sum(make_reward(term)(nucleons_gev, clusters, mask) for term in TERMS)
    total_mev = sum(
        make_reward(term, energy_scale=MEV_PER_GEV)(nucleons_mev, clusters, mask)
        for term in TERMS
    )
    torch.testing.assert_close(
        total_mev / MEV_PER_GEV, total_gev, rtol=1e-11, atol=1e-13
    )


def test_two_proton_kinetic_and_coulomb_energies_share_the_gev_scale():
    nucleons, clusters, mask = prepared_nucleons()
    kinetic = KineticEnergyReward()(nucleons, clusters, mask)
    coulomb = CoulombEnergyReward(e_squared=1.44 / MEV_PER_GEV)(
        nucleons, clusters, mask
    )

    # First pair: |p*| = 0.1 GeV, m = 0.938 GeV, r = 2 fm.
    expected_kinetic_gev = 2 * (math.sqrt(0.938**2 + 0.1**2) - 0.938)
    expected_coulomb_gev = 0.72 / MEV_PER_GEV
    assert kinetic[0, 0].item() == pytest.approx(expected_kinetic_gev, rel=1e-11)
    assert coulomb[0, 0].item() == pytest.approx(expected_coulomb_gev, rel=1e-12)
    total_gev = kinetic[0, 0].item() + coulomb[0, 0].item()
    assert total_gev * MEV_PER_GEV == pytest.approx(
        expected_kinetic_gev * MEV_PER_GEV + 0.72, rel=1e-11
    )


@pytest.mark.parametrize("term", POTENTIALS)
def test_fm_and_metre_coordinates_give_the_same_potential(term):
    metres_per_fm = 1e-15
    nucleons_fm, clusters, mask = prepared_nucleons()
    nucleons_m, _, _ = prepared_nucleons(length_scale=metres_per_fm)
    energy_fm = make_reward(term)(nucleons_fm, clusters, mask)
    energy_m = make_reward(term, length_scale=metres_per_fm)(nucleons_m, clusters, mask)
    torch.testing.assert_close(energy_m, energy_fm, rtol=1e-11, atol=1e-13)


def test_mev_coupling_in_a_gev_batch_exposes_the_factor_of_1000():
    nucleons, clusters, mask = prepared_nucleons()
    converted = CoulombEnergyReward(e_squared=0.00144)(nucleons, clusters, mask)
    unconverted = CoulombEnergyReward(e_squared=1.44)(nucleons, clusters, mask)
    # This diagnoses a caller mistake; bare tensors carry no unit metadata.
    torch.testing.assert_close(unconverted, MEV_PER_GEV * converted)
    assert unconverted[0, 0].item() == pytest.approx(0.72)
    assert converted[0, 0].item() == pytest.approx(0.00072)
