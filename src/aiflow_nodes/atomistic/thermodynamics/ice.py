"""Free energy of proton-disordered ice from that of one proton arrangement."""

import numpy as np
from aiflow.core import as_function_node

# Pauling's estimate of the residual entropy of ice: the 2N O-O bonds of N
# molecules each have a proton in one of 2 positions (4^N arrangements), and only
# 6 of the 16 ways to place the protons around an oxygen obey the ice rules, so
# the number of arrangements is 4^N * (6/16)^N = (3/2)^N and S = k_B ln(3/2) per
# molecule.
PAULING_ENTROPY_PER_MOLECULE = np.log(1.5)  # in units of k_B


@as_function_node("free_energy_disordered")
def AddPaulingEntropy(
    free_energy: list,
    temperature: list,
    atoms_per_molecule: int = 3,
) -> np.ndarray:
    """Add the configurational entropy of proton disorder to a free energy.

    A free-energy calculation of one fixed proton arrangement leaves out the
    entropy of the many equivalent arrangements. Assuming they all have the same
    free energy, the free energy of disordered ice is
    ``F - T * k_B * ln(3/2)`` per molecule (Pauling's estimate, which is within
    about 0.1% of the exact residual entropy).

    Args:
        free_energy (list): free energy of one arrangement in eV/atom
        temperature (list): temperatures in K, one per free-energy value
        atoms_per_molecule (int): atoms per molecule, 3 for H2O; converts the
            entropy to per atom
    Returns:
        np.ndarray: free energy of the disordered ice in eV/atom
    """
    from scipy.constants import physical_constants

    k_b = physical_constants["Boltzmann constant in eV/K"][0]
    free_energy = np.asarray(free_energy, dtype=float)
    temperature = np.asarray(temperature, dtype=float)
    entropy = k_b * PAULING_ENTROPY_PER_MOLECULE / atoms_per_molecule
    free_energy_disordered = free_energy - temperature * entropy
    return free_energy_disordered


@as_function_node("fig")
def PlotIceFreeEnergy(
    temperature: list,
    free_energy: list,
    free_energy_disordered: list,
):
    """Plot the free energy of one proton arrangement and of disordered ice.

    Args:
        temperature (list): temperatures in K
        free_energy (list): free energy of one arrangement in eV/atom
        free_energy_disordered (list): the same with the Pauling entropy added
    Returns:
        figure with both curves
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot(temperature, free_energy, label="one proton arrangement")
    ax.plot(temperature, free_energy_disordered, label="proton-disordered ice")
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Free energy (eV/atom)")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig
