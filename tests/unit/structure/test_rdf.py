"""Pair correlation functions: coordination of a molecule and the ideal-gas limit."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule

from aiflow_nodes.atomistic.structure.rdf import PairCorrelation


def _coordination(r, g, n_b, volume, r_cut):
    """Number of neighbours within r_cut per central atom, from g(r)."""
    dr = r[1] - r[0]
    inside = r < r_cut
    return float(np.sum(4 * np.pi * r[inside] ** 2 * g[inside] * dr * n_b / volume))


def test_isolated_water_has_two_hydrogens_at_the_bond_length():
    water = molecule("H2O")
    water.set_cell([20.0, 20.0, 20.0])
    water.center()
    water.pbc = True

    r, g = PairCorrelation(
        structures=[water], element_a="O", element_b="H", r_max=1.3, bins=130
    ).run()

    assert _coordination(r, g, n_b=2, volume=8000.0, r_cut=1.3) == pytest.approx(
        2.0, rel=0.02
    )
    assert r[np.argmax(g)] == pytest.approx(0.96, abs=0.03)

    r, g = PairCorrelation(
        structures=[water], element_a="O", element_b="O", r_max=1.3, bins=130
    ).run()
    assert not g.any()  # a single O has no O neighbour within 1.3 Å


@pytest.mark.parametrize(("a", "b"), [("O", "O"), ("O", "H"), ("H", "H")])
def test_uncorrelated_atoms_give_one(a, b):
    rng = np.random.default_rng(0)
    n = 3000
    box = 25.0
    atoms = Atoms(
        ["O"] * (n // 3) + ["H"] * (n - n // 3),
        positions=rng.uniform(0, box, (n, 3)),
        cell=[box] * 3,
        pbc=True,
    )
    r, g = PairCorrelation(
        structures=[atoms], element_a=a, element_b=b, r_max=6.0, bins=40
    ).run()
    assert g[r > 2.0].mean() == pytest.approx(1.0, abs=0.05)


def test_pair_correlation_needs_both_elements():
    atoms = Atoms("O2", positions=[[0, 0, 0], [0, 0, 1.2]], cell=[10] * 3, pbc=True)
    with pytest.raises(ValueError, match="both O and H"):
        PairCorrelation._original_func(structures=[atoms], element_a="O", element_b="H")


def _two_waters():
    atoms = molecule("H2O") + molecule("H2O")
    atoms.positions[3:] += (2.8, 0.0, 0.0)
    atoms.set_cell([15.0, 15.0, 15.0])
    atoms.center()
    atoms.pbc = True
    return atoms


def test_excluding_intramolecular_pairs_removes_the_bond_peaks():
    atoms = _two_waters()
    kwargs = {"structures": [atoms], "r_max": 6.0, "bins": 120}

    r, g_all = PairCorrelation(element_a="O", element_b="H", **kwargs).run()
    _, g_inter = PairCorrelation(
        element_a="O", element_b="H", exclude_intramolecular=True, **kwargs
    ).run()
    assert g_all[r < 1.3].max() > 0  # the O-H bond
    assert not g_inter[r < 1.3].any()  # gone
    assert g_inter.any()  # the hydrogen bond between the molecules stays

    _, h_all = PairCorrelation(element_a="H", element_b="H", **kwargs).run()
    _, h_inter = PairCorrelation(
        element_a="H", element_b="H", exclude_intramolecular=True, **kwargs
    ).run()
    assert h_all[(r > 1.4) & (r < 1.7)].max() > 0  # the H-H distance in the molecule
    assert not h_inter[(r > 1.4) & (r < 1.7)].any()


def test_excluding_intramolecular_pairs_needs_water():
    atoms = Atoms("O2", positions=[[0, 0, 0], [0, 0, 1.2]], cell=[10] * 3, pbc=True)
    with pytest.raises(ValueError, match="H2O"):
        PairCorrelation._original_func(
            structures=[atoms],
            element_a="O",
            element_b="O",
            exclude_intramolecular=True,
        )


def test_unidentifiable_structures_are_skipped_when_excluding_intramolecular():
    good = _two_waters()
    broken = good.copy()
    # an H of the first molecule right next to the second molecule's O
    broken.positions[1] = broken.positions[3] + (0.5, 0.0, 0.0)

    kwargs = {"element_a": "O", "element_b": "H", "exclude_intramolecular": True}
    _, g_good = PairCorrelation(structures=[good], **kwargs).run()
    _, g_both = PairCorrelation(structures=[good, broken], **kwargs).run()
    np.testing.assert_allclose(g_both, g_good)
