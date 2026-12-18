"""Proton-disordered ice Ih: the Bernal-Fowler rules, zero polarisation, seeds."""

import numpy as np
import pytest
from ase.geometry import get_distances

from aiflow_nodes.atomistic.assyst2.molecules import _water_molecules
from aiflow_nodes.atomistic.structure.ice import IceIh

build = IceIh._original_func


def _distances(ice, first, second):
    a = [i for i, s in enumerate(ice.symbols) if s == first]
    b = [i for i, s in enumerate(ice.symbols) if s == second]
    return get_distances(ice.positions[a], ice.positions[b], cell=ice.cell, pbc=True)[1]


def test_every_oxygen_has_two_hydrogens_of_its_own_and_accepts_two():
    ice = build(nx=2, ny=2, nz=2, seed=3)
    assert len(ice) == 3 * 64
    assert len(_water_molecules(ice)) == 64
    nearby = _distances(ice, "O", "H") < 2.2  # own hydrogens and the two accepted
    assert (nearby.sum(axis=1) == 4).all()
    assert ((_distances(ice, "O", "H") < 1.2).sum(axis=1) == 2).all()


def test_every_bond_between_oxygens_carries_exactly_one_hydrogen():
    ice = build(nx=2, ny=2, nz=2, seed=5)
    oo = _distances(ice, "O", "O")
    np.fill_diagonal(oo, np.inf)
    assert ((oo < 3.2).sum(axis=1) == 4).all()  # tetrahedral lattice
    # 64 oxygens with 4 bonds each share 128 bonds, and the 128 hydrogens each
    # sit within 2.2 A of two oxygens: one per bond
    n_bonds = int((oo < 3.2).sum() // 2)
    n_hydrogens = int((_distances(ice, "O", "H") < 2.2).sum() // 2)
    assert n_bonds == n_hydrogens == 2 * 64


def test_the_net_polarisation_of_the_cell_vanishes():
    for seed in (1, 2, 3):
        ice = build(nx=2, ny=2, nz=2, seed=seed)
        total = np.zeros(3)
        for o, h1, h2 in _water_molecules(ice):
            for h in (h1, h2):
                total += ice.get_distance(o, h, mic=True, vector=True)
        np.testing.assert_allclose(total, 0.0, atol=1e-8)


def test_the_density_is_that_of_ice_ih():
    ice = build(nx=2, ny=2, nz=2)
    mass = ice.get_masses().sum() * 1.66054  # g/cm^3 with the volume in A^3
    assert 0.90 < mass / ice.get_volume() < 0.95


def test_the_same_seed_gives_the_same_structure_and_another_seed_another():
    a, b, c = build(seed=1), build(seed=1), build(seed=2)
    np.testing.assert_array_equal(a.positions, b.positions)
    assert not np.allclose(a.positions, c.positions)
    np.testing.assert_allclose(a.positions[::3], c.positions[::3])  # same oxygens


def test_a_cell_too_small_for_the_bonds_is_rejected():
    with pytest.raises(ValueError, match="too small"):
        build(nx=1, ny=2, nz=2)
