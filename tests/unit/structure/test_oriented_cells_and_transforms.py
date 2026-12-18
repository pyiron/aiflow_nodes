"""Tests for the oriented cubic cells in structure/build.py (FCCOrientedCell,
OrientedCubicCell) and the transforms in structure/transform.py (AddVacuum,
SetPBC, FreezeOuterRing, ReorderAtoms' checks)."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.constraints import FixAtoms

from aiflow_nodes.atomistic.structure.build import FCCOrientedCell, OrientedCubicCell
from aiflow_nodes.atomistic.structure.transform import (
    AddVacuum,
    FreezeOuterRing,
    ReorderAtoms,
    SetPBC,
    _bools,
    _xy_centre,
)

A = 4.05


class TestFCCOrientedCell:
    @pytest.mark.parametrize(
        "miller, c_length",
        [
            ("100", A),
            ("010", A),
            ("110", A * np.sqrt(2) / 2),
            ("1,0,1", A * np.sqrt(2) / 2),
            ("111", A * np.sqrt(3)),
        ],
    )
    def test_orthogonal_cell_with_the_normal_along_z(self, miller, c_length):
        cell = FCCOrientedCell._original_func("Al", A, miller, supercell="1,1,2")
        lengths = cell.cell.lengths()
        assert np.allclose(cell.cell.angles(), 90)
        assert lengths[2] == pytest.approx(2 * c_length)
        # four atoms per conventional-cell volume
        assert len(cell) == pytest.approx(4 * cell.get_volume() / A**3)

    def test_rejects_another_family(self):
        with pytest.raises(ValueError, match="Unsupported miller_indices"):
            FCCOrientedCell._original_func("Al", A, "112")


class TestOrientedCubicCell:
    def test_bcc_default_axes(self):
        a = 3.165
        cell = OrientedCubicCell._original_func("W", a, size="1, 1, 2")
        assert np.allclose(cell.cell.lengths(), [a * np.sqrt(2), a * np.sqrt(2), 2 * a])
        assert len(cell) == 8
        assert all(cell.pbc)

    @pytest.mark.parametrize("structure", ["fcc", "sc", "diamond"])
    def test_other_cubic_lattices(self, structure):
        cell = OrientedCubicCell._original_func(
            "Si",
            5.43,
            crystalstructure=structure,
            x="1, 0, 0",
            y="0, 1, 0",
            z="0, 0, 1",
        )
        assert np.allclose(cell.cell.lengths(), 5.43)
        assert len(cell) == {"fcc": 4, "sc": 1, "diamond": 8}[structure]

    def test_rejects_non_orthogonal_axes(self):
        with pytest.raises(ValueError, match="not orthogonal"):
            OrientedCubicCell._original_func("W", 3.165, x="1, 1, 0", y="1, 0, 0")

    def test_rejects_a_left_handed_set(self):
        with pytest.raises(ValueError, match="right-handed"):
            OrientedCubicCell._original_func("W", 3.165, z="0, 0, -1")

    def test_rejects_the_wrong_number_of_indices(self):
        with pytest.raises(ValueError, match="3 comma-separated integers"):
            OrientedCubicCell._original_func("W", 3.165, x="[1, -1]")


class TestAddVacuum:
    def test_along_z_is_ase_add_vacuum(self):
        from ase.build import add_vacuum

        slab = bulk("Al", cubic=True)
        reference = slab.copy()
        add_vacuum(reference, 10.0)
        out = AddVacuum._original_func(slab, vacuum=10.0)
        assert np.allclose(out.cell, reference.cell)
        assert np.allclose(out.positions, slab.positions)
        assert slab.cell[2, 2] == pytest.approx(A)  # input untouched

    def test_along_x_of_a_skewed_cell_adds_the_true_gap(self):
        slab = Atoms("Al", cell=[[4.0, 0, 0], [2.0, 4.0, 0], [0, 0, 5.0]])
        out = AddVacuum._original_func(slab, vacuum=6.0, direction="y")
        normal = np.cross(out.cell[2], out.cell[0])
        normal /= np.linalg.norm(normal)
        assert abs(np.dot(out.cell[1], normal)) == pytest.approx(4.0 + 6.0)
        assert np.allclose(out.cell[[0, 2]], slab.cell[[0, 2]])

    def test_rejects_a_collapsing_cell(self):
        with pytest.raises(ValueError, match="collapse"):
            AddVacuum._original_func(bulk("Al", cubic=True), vacuum=-5.0)


class TestSetPBC:
    @pytest.mark.parametrize(
        "text, expected",
        [
            ("True, True, False", [True, True, False]),
            ("T T F", [True, True, False]),
            ("1, 0, 1", [True, False, True]),
            ("[yes, no, no]", [True, False, False]),
            ("False", [False, False, False]),
        ],
    )
    def test_parses_pbc_strings(self, text, expected):
        assert _bools(text) == expected

    @pytest.mark.parametrize(
        "text, match", [("maybe", "cannot read"), ("T, F", "1 or 3")]
    )
    def test_rejects_unreadable_pbc(self, text, match):
        with pytest.raises(ValueError, match=match):
            _bools(text)

    def test_sets_pbc_and_keeps_positions(self):
        atoms = Atoms("Al", positions=[[5.0, 0.5, 0.5]], cell=[4.0] * 3, pbc=True)
        out = SetPBC._original_func(atoms, pbc="True, False, False")
        assert list(out.pbc) == [True, False, False]
        assert np.allclose(out.positions, atoms.positions)
        assert all(atoms.pbc)  # input untouched

    def test_wrap_folds_along_the_old_periodic_axes(self):
        atoms = Atoms(
            "Al", positions=[[5.0, 0.5, 9.0]], cell=[4.0] * 3, pbc=[True, True, False]
        )
        out = SetPBC._original_func(atoms, pbc="F, F, F", wrap=True)
        assert np.allclose(out.positions, [[1.0, 0.5, 9.0]])
        assert not any(out.pbc)


class TestFreezeOuterRing:
    @pytest.fixture
    def disc(self):
        """Atoms on a line from the cell's x-y centre outwards, 1 Å apart."""
        positions = [[40.0 + r, 40.0, 1.0] for r in range(0, 31)]
        return Atoms(f"W{len(positions)}", positions=positions, cell=[80.0, 80.0, 3.0])

    def test_fixes_atoms_beyond_r_minus_width(self, disc):
        out, n_fixed = FreezeOuterRing._original_func(
            disc, radius_nm=3.0, ring_width_A=10.0
        )
        (constraint,) = out.constraints
        assert isinstance(constraint, FixAtoms)
        assert sorted(constraint.get_indices()) == list(range(21, 31))  # r > 20 Å
        assert n_fixed == 10
        assert not disc.constraints  # input untouched

    def test_replaces_existing_constraints(self, disc, capsys):
        disc.set_constraint(FixAtoms(indices=[0]))
        out, _ = FreezeOuterRing._original_func(disc, radius_nm=3.0, ring_width_A=10.0)
        assert 0 not in out.constraints[0].get_indices()
        assert "replacing" in capsys.readouterr().out

    def test_rejects_a_ring_wider_than_the_radius(self, disc):
        with pytest.raises(ValueError, match="no mobile core left"):
            FreezeOuterRing._original_func(disc, radius_nm=1.0, ring_width_A=10.0)

    def test_rejects_a_radius_beyond_every_atom(self, disc):
        with pytest.raises(ValueError, match="no atom beyond"):
            FreezeOuterRing._original_func(disc, radius_nm=10.0, ring_width_A=10.0)

    def test_centre_is_the_cell_xy_centre_plus_celldisp(self, disc):
        assert np.allclose(_xy_centre(disc), [40.0, 40.0, 0.0])
        disc.set_celldisp([1.0, 2.0, 3.0])
        assert np.allclose(_xy_centre(disc), [41.0, 42.0, 0.0])


def test_reorder_atoms_rejects_a_non_permutation():
    with pytest.raises(ValueError, match="permutation"):
        ReorderAtoms._original_func(bulk("Al", cubic=True), order=[0, 0, 1, 2])
