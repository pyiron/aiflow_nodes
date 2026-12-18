"""Tests for the staging module aiflow_nodes.StructureIONodes."""

import os

import numpy as np
from ase.build import bulk
from ase.constraints import FixAtoms
from ase.io import read

from aiflow_nodes.StructureIONodes import WriteStructure

write_structure = WriteStructure._original_func


def _atoms():
    atoms = bulk("W", "bcc", a=3.165, cubic=True).repeat((2, 2, 1))
    atoms.pbc = (False, False, True)
    return atoms


def test_extxyz_roundtrip(tmp_path):
    atoms = _atoms()
    path = write_structure(atoms, filename=str(tmp_path / "sub" / "notch.extxyz"))
    assert os.path.isabs(path) and os.path.isfile(path)
    back = read(path)
    assert back.get_chemical_symbols() == atoms.get_chemical_symbols()
    np.testing.assert_allclose(back.get_positions(), atoms.get_positions())
    np.testing.assert_allclose(back.cell.array, atoms.cell.array)
    assert list(back.pbc) == [False, False, True]


def test_relative_filename_and_explicit_format(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = write_structure(_atoms(), filename="POSCAR_notch", format="vasp")
    assert path == str(tmp_path / "POSCAR_notch")
    assert len(read(path, format="vasp")) == len(_atoms())


def test_constrained_structure_writes(tmp_path):
    atoms = _atoms()
    atoms.set_constraint(FixAtoms(indices=[0, 1]))
    path = write_structure(atoms, filename=str(tmp_path / "ring.extxyz"))
    assert len(read(path)) == len(atoms)
