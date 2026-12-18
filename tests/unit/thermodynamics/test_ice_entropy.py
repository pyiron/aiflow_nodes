"""Pauling entropy added to the free energy of one proton arrangement."""

import numpy as np
import pytest
from scipy.constants import physical_constants

from aiflow_nodes.atomistic.thermodynamics.ice import (
    AddPaulingEntropy,
    PlotIceFreeEnergy,
)

K_B = physical_constants["Boltzmann constant in eV/K"][0]


def test_the_free_energy_drops_by_t_k_ln_three_halves_per_molecule():
    free_energy = AddPaulingEntropy._original_func(
        free_energy=[-0.5, -0.5], temperature=[100.0, 200.0]
    )
    expected = -0.5 - np.array([100.0, 200.0]) * K_B * np.log(1.5) / 3
    np.testing.assert_allclose(free_energy, expected)


def test_nothing_is_added_at_zero_temperature():
    free_energy = AddPaulingEntropy._original_func(
        free_energy=[-0.5], temperature=[0.0]
    )
    np.testing.assert_allclose(free_energy, [-0.5])


def test_the_entropy_of_one_molecule_is_kb_ln_three_halves():
    # one atom per molecule turns the per-atom value into the per-molecule one
    free_energy = AddPaulingEntropy._original_func(
        free_energy=[0.0], temperature=[300.0], atoms_per_molecule=1
    )
    np.testing.assert_allclose(free_energy, [-300.0 * K_B * np.log(1.5)])
    # per mole this is R ln(3/2) = 3.371 J/(mol K); the measured value is 3.41
    molar = np.log(1.5) * physical_constants["molar gas constant"][0]
    assert molar == pytest.approx(3.371, abs=1e-3)


def test_the_plot_has_both_curves_and_labelled_axes():
    fig = PlotIceFreeEnergy._original_func(
        temperature=[100.0, 200.0],
        free_energy=[-0.5, -0.51],
        free_energy_disordered=[-0.501, -0.512],
    )
    ax = fig.axes[0]
    assert len(ax.lines) == 2
    assert ax.get_xlabel() == "Temperature (K)"
    assert "eV/atom" in ax.get_ylabel()
