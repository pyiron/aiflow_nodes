"""Uncorrelated MEAM snapshots of NiTi B19' for free-energy perturbation to DFT.

An equilibrium NPT run at the target temperature, sampled every statistical
inefficiency.  B19' is monoclinic, so the pressure is given per cell component
(xx, yy, zz, xy, xz, yz): an isotropic barostat would freeze the monoclinic
angle.  For cubic B2 a scalar ``pressure=0.0`` is right (an orthogonal box
cannot take shear components).

Next: evaluate the snapshots with DFT and the potential on identical cells and
pass both energy lists to ``FreeEnergyPerturbation``
(``aiflow_nodes.atomistic.property.sampling``) at the same temperature; add its
ΔG to calphy's G(T) of the phase.
"""

from aiflow.core import Workflow

from aiflow_nodes.atomistic.calculator.data import InputCalcMD
from aiflow_nodes.atomistic.engine.lammps import (
    CreateLammpsMDInput,
    CreateLammpsStructure,
    GetPotential,
    ParseLammpsOutput,
    RunLammpsCalculation,
)
from aiflow_nodes.atomistic.property.sampling import SelectUncorrelatedSnapshots
from aiflow_nodes.atomistic.structure.build_intermetallic import BinaryB19PrimeBulk
from aiflow_nodes.atomistic.structure.transform import RepeatXYZ

wf = Workflow("niti_fep_snapshots")

wf.unit_cell = BinaryB19PrimeBulk()

wf.supercell = RepeatXYZ(structure=wf.unit_cell, repeat_x=5, repeat_y=4, repeat_z=3)

wf.potential = GetPotential(
    structure=wf.unit_cell, type_filter="meam", name_filter="Ko-W-S Ni-Ti"
)

wf.md_settings = InputCalcMD(
    temperature=300.0,
    pressure=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    n_ionic_steps=100_000,
    n_print=100,
)

wf.lammps_structure = CreateLammpsStructure(
    structure=wf.supercell,
    potential=wf.potential.outputs.potential_name,
    working_directory="niti_b19prime_npt_300K",
)

wf.lammps_input = CreateLammpsMDInput(
    io_bundle=wf.lammps_structure, calc_dataclass=wf.md_settings
)

wf.lammps_run = RunLammpsCalculation(io_bundle=wf.lammps_input)

wf.md_output = ParseLammpsOutput(io_bundle=wf.lammps_run.outputs.io_bundle)

wf.snapshots = SelectUncorrelatedSnapshots(md_output=wf.md_output, n_snapshots=100)
