"""Tests for LammpsFrozenTypeNodes.MarkFrozenType, on data files written by
lammpsparser through CreateLammpsStructure (no LAMMPS run)."""

import pandas as pd
import pytest
from ase.build import bulk
from ase.constraints import FixAtoms, FixedLine

from aiflow_nodes.atomistic.engine.lammps import CreateLammpsStructure
from aiflow_nodes.atomistic.engine.lammps_input import LammpsPotential
from aiflow_nodes.LammpsFrozenTypeNodes import MarkFrozenType


def _potential(
    species=("W",), coeff="pair_coeff * * /p/lib.meam W /p/W.meam W\n", extra=()
):
    return pd.DataFrame(
        {
            "Name": ["test"],
            "Filename": [["/p/lib.meam", "/p/W.meam"]],
            "Model": ["Custom"],
            "Species": [list(species)],
            "Config": [["pair_style meam\n", coeff, *extra]],
        }
    )


def _bundle(structure, potential=None):
    return CreateLammpsStructure._original_func(
        structure=structure,
        potential=potential if potential is not None else _potential(),
    )


def _atom_types(data):
    lines = data.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.strip() == "Atoms")
    rows = [ln for ln in lines[start + 1 :] if ln.strip()]
    return {int(r.split()[0]): int(r.split()[1]) for r in rows}


@pytest.fixture
def w_ring():
    s = bulk("W", cubic=True).repeat((3, 3, 2))
    s.set_constraint(FixAtoms(indices=[0, 1, 2, 7, 30, 35]))
    return s


class TestMarkFrozenType:
    def test_ring_atoms_get_type_2(self, w_ring):
        before = _bundle(w_ring)
        io, group, group_id = MarkFrozenType._original_func(before)
        assert group == "group ring type 2\n" and group_id == "ring"
        types = _atom_types(io.lammps_structure_string)
        assert len(types) == len(w_ring)
        assert {i for i, t in types.items() if t == 2} == {1, 2, 3, 8, 31, 36}
        assert set(types.values()) == {1, 2}
        assert "2 atom types" in io.lammps_structure_string
        masses = [ln for ln in io.lammps_structure_string.splitlines() if "# (W)" in ln]
        assert [ln.split()[:2] for ln in masses] == [
            ["1", "183.840000"],
            ["2", "183.840000"],
        ]

    def test_only_the_type_column_changes(self, w_ring):
        before = _bundle(w_ring)
        io, _, _ = MarkFrozenType._original_func(before)
        a = before.lammps_structure_string.splitlines()
        b = io.lammps_structure_string.splitlines()
        assert len(b) == len(a) + 1  # one mass line
        changed = [
            (x, y)
            for x, y in zip(
                [ln for ln in a if "# (W)" not in ln and "atom types" not in ln],
                [ln for ln in b if "# (W)" not in ln and "atom types" not in ln],
            )
            if x != y
        ]
        assert len(changed) == 6
        for x, y in changed:
            xs, ys = x.split(), y.split()
            assert xs[0] == ys[0] and xs[2:] == ys[2:] and (xs[1], ys[1]) == ("1", "2")

    def test_pair_coeff_extended_species_kept(self, w_ring):
        before = _bundle(w_ring)
        io, _, _ = MarkFrozenType._original_func(before)
        row = io.potential.iloc[0]
        assert list(row["Species"]) == ["W"]
        assert row["Config"][1] == "pair_coeff * * /p/lib.meam W /p/W.meam W W\n"
        # the input is not changed
        assert before.potential.iloc[0]["Config"][1].endswith("W.meam W\n")
        assert "1 atom types" in before.lammps_structure_string
        # LammpsPotential writes the extended line
        _, content = LammpsPotential._original_func(io_bundle=io)
        assert "pair_coeff * * /p/lib.meam W /p/W.meam W W" in content

    def test_mass_lines_copied(self, w_ring):
        io, _, _ = MarkFrozenType._original_func(
            _bundle(w_ring, _potential(extra=("mass 1 183.84\n",)))
        )
        assert io.potential.iloc[0]["Config"][-2:] == [
            "mass 1 183.84\n",
            "mass 2 183.84\n",
        ]

    def test_two_elements_only_frozen_ones_get_types(self):
        s = bulk("W", cubic=True).repeat((2, 2, 2))
        s.symbols[[0, 3]] = "Mo"
        s.set_constraint(FixAtoms(indices=[0, 1]))  # one Mo, one W
        pot = _potential(species=("Mo", "W"), coeff="pair_coeff * * lib Mo W p Mo W\n")
        io, group, _ = MarkFrozenType._original_func(_bundle(s, pot))
        assert group == "group ring type 3 4\n"
        assert (
            io.potential.iloc[0]["Config"][1] == "pair_coeff * * lib Mo W p Mo W Mo W\n"
        )
        types = _atom_types(io.lammps_structure_string)
        assert types[1] == 3 and types[2] == 4 and types[4] == 1 and types[3] == 2
        assert "4 atom types" in io.lammps_structure_string

    def test_custom_group_id(self, w_ring):
        _, group, group_id = MarkFrozenType._original_func(
            _bundle(w_ring), group_id="frozen"
        )
        assert group == "group frozen type 2\n" and group_id == "frozen"

    def test_raises_when_marked_twice(self, w_ring):
        io, _, _ = MarkFrozenType._original_func(_bundle(w_ring))
        with pytest.raises(ValueError, match="already marked"):
            MarkFrozenType._original_func(io)

    @pytest.mark.parametrize(
        "make, match",
        [
            (lambda s: s.set_constraint(), "no FixAtoms"),
            (lambda s: s.set_constraint(FixedLine(0, [0, 0, 1])), "only FixAtoms"),
        ],
    )
    def test_raises_on_constraints(self, w_ring, make, match):
        b = _bundle(w_ring)
        make(b.structure)
        with pytest.raises(ValueError, match=match):
            MarkFrozenType._original_func(b)

    @pytest.mark.parametrize(
        "coeff, match",
        [
            ("pair_coeff 1 1 W.eam\n", "one element per type"),
            ("pair_coeff * * lib W p Mo\n", "one element per type"),
        ],
    )
    def test_raises_on_pair_coeff(self, w_ring, coeff, match):
        with pytest.raises(ValueError, match=match):
            MarkFrozenType._original_func(_bundle(w_ring, _potential(coeff=coeff)))

    def test_raises_on_hybrid_and_name_potential(self, w_ring):
        pot = _potential()
        pot.at[0, "Config"] = [
            "pair_style hybrid/overlay meam eam\n",
            "pair_coeff * * x W\n",
        ]
        with pytest.raises(ValueError, match="hybrid"):
            MarkFrozenType._original_func(_bundle(w_ring, pot))
        b = _bundle(w_ring)
        b.potential = "some-name"
        with pytest.raises(ValueError, match="DataFrame potential"):
            MarkFrozenType._original_func(b)
