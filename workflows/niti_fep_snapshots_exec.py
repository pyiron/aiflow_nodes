"""
Uncorrelated MEAM snapshots of NiTi B19' for free-energy perturbation to DFT.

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

from aiflow.core import Workflow, group_node

from aiflow_nodes.atomistic.calculator.data import InputCalcMD
from aiflow_nodes.atomistic.engine.lammps import GetPotential
from aiflow_nodes.atomistic.property.sampling import SelectUncorrelatedSnapshots
from aiflow_nodes.atomistic.structure.build_intermetallic import BinaryB19PrimeBulk
from aiflow_nodes.atomistic.structure.transform import RepeatXYZ
from aiflow_nodes.executors import SlurmExecutor

# ── Group node factories ─────────────────────────────


@group_node("out")
def lammps(structure, potential, calc_dataclass, working_directory="."):
    from aiflow.core import Workflow

    from aiflow_nodes.atomistic.engine.lammps import (
        CreateLammpsMDInput,
        CreateLammpsStructure,
        ParseLammpsOutput,
        RunLammpsCalculation,
    )

    inner_wf = Workflow("lammps")
    inner_wf.lammps_structure = CreateLammpsStructure(
        structure=structure, potential=potential, working_directory=working_directory
    )
    inner_wf.lammps_input = CreateLammpsMDInput(
        io_bundle=inner_wf.lammps_structure, calc_dataclass=calc_dataclass
    )
    inner_wf.lammps_run = RunLammpsCalculation(
        io_bundle=inner_wf.lammps_input, debug=False, executor=None
    )
    inner_wf.md_output = ParseLammpsOutput(
        io_bundle=inner_wf.lammps_run.outputs.io_bundle
    )
    return inner_wf.md_output.outputs.out


wf = Workflow("niti_fep_snapshots_exec")
wf.storage_enabled = True

wf.SlurmExecutor = SlurmExecutor(
    partition="s.cmmg",
    run_time_max=3600,
    pysqa_config_directory="/cmmc/u/system/SLES12/soft/pyiron/dev/pyiron-resources-cmmc/queues",
    cache_directory="/u/neugebau/cache_slurm",
)

wf.md_settings = InputCalcMD(
    n_ionic_steps=100000, pressure=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
)

wf.unit_cell = BinaryB19PrimeBulk()

wf.supercell = RepeatXYZ(structure=wf.unit_cell, repeat_x=5, repeat_y=4, repeat_z=3)

wf.potential = GetPotential(
    structure=wf.unit_cell, type_filter="meam", name_filter="Ko-W-S Ni-Ti"
)

wf.lammps = lammps(
    structure=wf.supercell,
    potential=wf.potential.outputs.potential_name,
    calc_dataclass=wf.md_settings,
    working_directory="niti_b19prime_npt_300K",
    store=True,
    executor=wf.SlurmExecutor,
)

wf.snapshots = SelectUncorrelatedSnapshots(md_output=wf.lammps, n_snapshots=100)
