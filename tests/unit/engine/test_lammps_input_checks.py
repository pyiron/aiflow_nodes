"""Input checks of the modular LAMMPS input nodes added in this port:
LammpsMinimize's shear box/relax on an orthogonal cell and AssembleLammpsInput's
mode; and the per-atom compute columns ParseLammpsOutput reads from a dump."""

import pytest
from ase.build import bulk

from aiflow_nodes.atomistic.engine.lammps import LammpsIOBundle, _dump_compute_columns
from aiflow_nodes.atomistic.engine.lammps_input import (
    AssembleLammpsInput,
    LammpsMinimize,
)


def _bundle():
    return LammpsIOBundle(structure=bulk("Al", cubic=True), potential="unused")


def test_shear_box_relax_needs_a_triclinic_cell():
    with pytest.raises(ValueError, match="needs a triclinic box"):
        LammpsMinimize._original_func(
            io_bundle=_bundle(), pressure="0.0, 0.0, 0.0, 0.0, 0.0, 0.0"
        )


def test_assemble_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="Unknown mode"):
        AssembleLammpsInput._original_func(io_bundle=_bundle(), mode="relax")


class TestDumpComputeColumns:
    def test_names_in_column_order_once_each(self, tmp_path):
        (tmp_path / "dump.out").write_text(
            "ITEM: TIMESTEP\n0\n"
            "ITEM: ATOMS id type x y z c_stress[1] c_stress[2] c_pe f_ave\n"
            "1 1 0 0 0 1 2 3 4\n"
        )
        assert _dump_compute_columns(str(tmp_path), "dump.out") == ["stress", "pe"]

    def test_no_dump_or_no_header_gives_nothing(self, tmp_path):
        assert _dump_compute_columns(str(tmp_path), "dump.out") == []
        (tmp_path / "dump.out").write_text("ITEM: TIMESTEP\n0\n")
        assert _dump_compute_columns(str(tmp_path), "dump.out") == []
