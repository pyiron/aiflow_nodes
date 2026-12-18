"""2D pair correlation around a water molecule, in a frame that moves with it."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from scipy.spatial.transform import Rotation

from aiflow_nodes.atomistic.structure.rdf import (
    PairCorrelation2D,
    PlotPairCorrelation2D,
)

BOND = 0.97
HALF_ANGLE = np.radians(52.25)
CELL = 30.0
VOLUME = CELL**3
R_MAX = 6.0
BINS = 60  # bins 0.2 Å wide; their centres are at +-0.1, +-0.3, ...


def _water(o, x_axis, y_axis):
    """H2O with its oxygen at `o`, mean O-H vector along `y_axis`, plane spanned by x, y."""
    o = np.asarray(o, float)
    return [
        ("O", o),
        ("H", o + BOND * (np.sin(HALF_ANGLE) * x_axis + np.cos(HALF_ANGLE) * y_axis)),
        ("H", o + BOND * (-np.sin(HALF_ANGLE) * x_axis + np.cos(HALF_ANGLE) * y_axis)),
    ]


def _structure(molecules):
    atoms = Atoms(
        symbols=[s for m in molecules for s, _ in m],
        positions=[p for m in molecules for _, p in m],
        cell=[CELL] * 3,
        pbc=True,
    )
    return atoms


def _value(x, y, g, at_x, at_y, tolerance=0.15):
    """Sum of g over the bins whose centre is within `tolerance` of (at_x, at_y).

    A point on a bin edge may fall into either of the two bins next to it.
    """
    columns = np.abs(x - at_x) <= tolerance
    rows = np.abs(y - at_y) <= tolerance
    return g[np.ix_(rows, columns)].sum()


@pytest.fixture
def pair():
    """B sits 3.1 Å above A along A's mean O-H vector, turned by 90° in the plane.

    In A's frame B's oxygen is at (0, 3.1). In B's frame, whose y axis is A's
    x axis and whose x axis is minus A's y axis, A's oxygen is at (3.1, 0).
    """
    centre = np.full(3, CELL / 2)
    ex, ey = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    a = _water(centre, ex, ey)
    b = _water(centre + 3.1 * ey, -ey, ex)
    return _structure([a, b])


def _map(structure, **kwargs):
    kwargs = {"r_max": R_MAX, "bins": BINS, "slab": 1.0} | kwargs
    return PairCorrelation2D(structures=[structure], **kwargs).run()


def test_neighbours_are_found_in_the_frame_of_their_molecule(pair):
    x, y, g_h, g_o = _map(pair)
    assert g_o.shape == g_h.shape == (BINS, BINS)
    # B's oxygen is above A (+y), not below
    assert _value(x, y, g_o, 0.0, 3.1) > 0
    assert _value(x, y, g_o, 0.0, -3.1) == 0
    # A's oxygen as seen from B, shown on both sides of x because the two
    # hydrogens are equivalent
    assert _value(x, y, g_o, 3.1, 0.0) > 0
    assert _value(x, y, g_o, -3.1, 0.0) == _value(x, y, g_o, 3.1, 0.0)
    assert _value(x, y, g_o, 0.0, 0.0) == 0  # the oxygen itself is not a neighbour


def test_map_is_the_same_for_a_rotated_structure(pair):
    reference = _map(pair)
    turned = pair.copy()
    turned.rotate(37.0, (1.0, 2.0, 3.0), center=(CELL / 2,) * 3, rotate_cell=True)
    for a, b in zip(reference, _map(turned), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-9)


def test_the_counts_follow_from_the_normalisation(pair):
    x, y, g_h, g_o = _map(pair)
    bin_area, thickness, n_centres = 0.2**2, 2.0, 2
    # each of the two molecules sees one oxygen and two hydrogens of the other
    assert g_o.sum() * n_centres * (2 / VOLUME) * bin_area * thickness == pytest.approx(
        2.0
    )
    assert g_h.sum() * n_centres * (4 / VOLUME) * bin_area * thickness == pytest.approx(
        4.0
    )


def test_the_hydrogens_of_the_neighbour_are_at_their_bond_geometry(pair):
    x, y, g_h, _ = _map(pair)
    # B's hydrogens, seen from A: B's x axis is -y_A, B's y axis is x_A, so they
    # are at O_B + 0.97 (+-sin * (-y_A) + cos * x_A)
    expected_y = 3.1 + BOND * np.sin(HALF_ANGLE)
    expected_x = BOND * np.cos(HALF_ANGLE)
    assert _value(x, y, g_h, expected_x, expected_y) > 0
    assert _value(x, y, g_h, expected_x, 3.1 - BOND * np.sin(HALF_ANGLE)) > 0


def test_the_slab_keeps_only_atoms_near_the_molecular_plane():
    centre = np.full(3, CELL / 2)
    ex, ey, ez = np.eye(3)
    above = _structure([_water(centre, ex, ey), _water(centre + 3.1 * ez, ex, ey)])
    assert not _map(above, slab=1.0)[3].any()  # no oxygen within 1 Å of the plane
    assert _map(above, slab=4.0)[3].any()


def test_an_isolated_molecule_has_no_neighbours():
    water = molecule("H2O")
    water.set_cell([CELL] * 3)
    water.center()
    water.pbc = True
    _, _, g_h, g_o = _map(water)
    assert not g_h.any()
    assert not g_o.any()


def test_random_molecules_give_one():
    rng = np.random.default_rng(0)
    cell, n_molecules, n_structures = 20.0, 20, 150
    total = {"h": np.zeros((BINS, BINS)), "o": np.zeros((BINS, BINS))}
    used = 0
    for _ in range(n_structures):
        rotations = Rotation.random(n_molecules, random_state=rng)
        molecules = []
        for rotation in rotations:
            ex, ey = rotation.apply(np.eye(3)[:2])
            molecules.append(_water(rng.uniform(0, cell, 3), ex, ey))
        atoms = _structure(molecules)
        atoms.set_cell([cell] * 3)
        atoms.wrap()
        try:
            _, _, g_h, g_o = _map(atoms)
        except ValueError:  # two molecules came too close to be told apart
            continue
        total["h"] += g_h
        total["o"] += g_o
        used += 1
    assert used > 50
    xs = np.linspace(-R_MAX, R_MAX, BINS + 1)
    centres = 0.5 * (xs[1:] + xs[:-1])
    radius = np.hypot(*np.meshgrid(centres, centres))
    far = (radius > 2.5) & (radius < 5.5)
    assert total["h"][far].mean() / used == pytest.approx(1.0, rel=0.1)
    assert total["o"][far].mean() / used == pytest.approx(1.0, rel=0.1)


def test_structures_that_are_not_water_are_rejected():
    from ase.build import bulk

    with pytest.raises(ValueError, match="intact H2O"):
        PairCorrelation2D(structures=[bulk("Cu")]).run()


def test_the_plot_shows_hydrogen_minus_oxygen(pair):
    x, y, g_h, g_o = _map(pair)
    fig = PlotPairCorrelation2D(x=x, y=y, g_hydrogen=g_h, g_oxygen=g_o).run()
    ax = fig.axes[0]
    np.testing.assert_allclose(ax.images[0].get_array(), g_h - g_o)
    low, high = ax.images[0].get_clim()
    assert low == -high  # symmetric about zero: hydrogen positive, oxygen negative
    assert "x" in ax.get_xlabel()
    assert "y" in ax.get_ylabel()
    assert list(ax.lines[0].get_data()) == [[0.0], [0.0]]  # the oxygen in the origin
