"""Real LAMMPS with an ACE water potential: the interface and a short coexistence run.

Needs an ACE potential for H and O (.yace): set ``ACE_WATER_POTENTIAL`` to its
path; LAMMPS is taken from ``ASE_LAMMPSRUN_COMMAND`` or the PATH.  Only checks that
the chain works, not the physics.
"""

import os
import shutil

import pytest

from aiflow_nodes.atomistic.structure.ice import IceIh
from aiflow_nodes.atomistic.thermodynamics.ice_melting import (
    IceCoexistenceSweep,
    IceFraction,
    IceLiquidCoexistence,
    IceLiquidInterface,
)

POTENTIAL = os.path.expanduser(os.environ.get("ACE_WATER_POTENTIAL", ""))

pytestmark = pytest.mark.skipif(
    not (
        os.path.isfile(POTENTIAL)
        and (os.environ.get("ASE_LAMMPSRUN_COMMAND") or shutil.which("lmp"))
    ),
    reason="needs ACE_WATER_POTENTIAL and LAMMPS",
)


@pytest.fixture(scope="module")
def ice():
    return IceIh._original_func(nx=2, ny=3, nz=2)


@pytest.fixture(scope="module")
def interface(ice, tmp_path_factory):
    return IceLiquidInterface._original_func(
        ice,
        POTENTIAL,
        liquid_temperature=900.0,
        n_steps=1500,
        working_directory=str(tmp_path_factory.mktemp("interface")),
    )


def test_the_interface_keeps_the_molecules_and_the_cell_but_loses_order(ice, interface):
    assert len(interface) == len(ice)
    assert sorted(interface.get_chemical_symbols()) == sorted(
        ice.get_chemical_symbols()
    )
    assert interface.cell.lengths() == pytest.approx(ice.cell.lengths())
    before = IceFraction._original_func([ice])[0]
    after = IceFraction._original_func([interface])[0]
    assert before == 1.0
    assert after < 0.9


def test_a_coexistence_run_returns_frames_and_a_thermo_table(interface, tmp_path):
    frames, thermo = IceLiquidCoexistence._original_func(
        interface,
        POTENTIAL,
        temperature=250.0,
        n_steps=200,
        n_frames=4,
        working_directory=str(tmp_path),
    )
    assert len(frames) == 5  # 4 intervals, with the starting configuration
    assert all(len(frame) == len(interface) for frame in frames)
    assert {"temp", "vol", "press", "time"} <= set(thermo.columns)
    assert thermo["time"].iloc[-1] == pytest.approx(200 * 0.0005, rel=0.05)


def test_the_same_seed_gives_the_same_interface(ice, interface, tmp_path):
    again = IceLiquidInterface._original_func(
        ice,
        POTENTIAL,
        liquid_temperature=900.0,
        n_steps=1500,
        working_directory=str(tmp_path),
    )
    assert again.positions == pytest.approx(interface.positions, abs=1e-6)


def test_a_sweep_gives_one_row_per_frame_and_temperature(interface, tmp_path):
    table = IceCoexistenceSweep._original_func(
        interface,
        POTENTIAL,
        temperatures=[240.0, 300.0],
        n_steps=100,
        n_frames=2,
        max_workers=2,
        working_directory=str(tmp_path),
    )
    assert list(table.columns) == ["temperature", "time", "ice_fraction"]
    assert len(table) == 6  # 2 intervals give 3 frames at each of 2 temperatures
    assert set(table["temperature"]) == {240.0, 300.0}
    assert table["ice_fraction"].between(0.0, 1.0).all()
    assert table["time"].iloc[0] == 0.0
    assert table["time"].iloc[-1] == pytest.approx(100 * 0.0005)


def test_a_slab_that_does_not_melt_is_refused(ice, tmp_path):
    with pytest.raises(ValueError, match="did not melt"):
        IceLiquidInterface._original_func(
            ice,
            POTENTIAL,
            liquid_temperature=150.0,
            ice_temperature=100.0,
            n_steps=300,
            working_directory=str(tmp_path),
        )
