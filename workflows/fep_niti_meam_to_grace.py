from aiflow.core import Workflow, group_node

from aiflow_nodes.atomistic.calculator.ase import StaticEnergy
from aiflow_nodes.atomistic.engine.ase import GRACE
from aiflow_nodes.atomistic.property.sampling import (
    CollectEnergies,
    FreeEnergyPerturbation,
    PlotFepDiagnostics,
)
from aiflow_nodes.controls import IterToDataFrame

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


@group_node("snapshots", "statistical_inefficiency", "n_discarded")
def Upstream_1473(
    n_snapshots=None,
    working_directory=".",
    store=False,
    type_filter="all",
    name_filter="",
    repeat_x=1,
    repeat_y=1,
    repeat_z=1,
    n_ionic_steps=10000,
    pressure=None,
    partition="normal",
    run_time_max=180,
    pysqa_config_directory=None,
    cache_directory="./cache",
):
    from aiflow.core import Workflow

    from aiflow_nodes.atomistic.calculator.data import InputCalcMD
    from aiflow_nodes.atomistic.engine.lammps import (
        GetPotential,
    )
    from aiflow_nodes.atomistic.property.sampling import SelectUncorrelatedSnapshots
    from aiflow_nodes.atomistic.structure.build_intermetallic import BinaryB19PrimeBulk
    from aiflow_nodes.atomistic.structure.transform import RepeatXYZ
    from aiflow_nodes.executors import SlurmExecutor

    inner_wf = Workflow("Upstream_1473")
    inner_wf.BinaryB19PrimeBulk = BinaryB19PrimeBulk()
    inner_wf.InputCalcMD = InputCalcMD(n_ionic_steps=n_ionic_steps, pressure=pressure)
    inner_wf.SlurmExecutor = SlurmExecutor(
        partition=partition,
        run_time_max=run_time_max,
        pysqa_config_directory=pysqa_config_directory,
        cache_directory=cache_directory,
    )
    inner_wf.GetPotential = GetPotential(
        structure=inner_wf.BinaryB19PrimeBulk,
        type_filter=type_filter,
        name_filter=name_filter,
    )
    inner_wf.RepeatXYZ = RepeatXYZ(
        structure=inner_wf.BinaryB19PrimeBulk,
        repeat_x=repeat_x,
        repeat_y=repeat_y,
        repeat_z=repeat_z,
    )
    inner_wf.lammps = lammps(
        structure=inner_wf.RepeatXYZ,
        potential=inner_wf.GetPotential.outputs.potential_name,
        calc_dataclass=inner_wf.InputCalcMD,
        working_directory=working_directory,
        store=store,
        executor=inner_wf.SlurmExecutor,
    )
    inner_wf.SelectUncorrelatedSnapshots = SelectUncorrelatedSnapshots(
        md_output=inner_wf.lammps, n_snapshots=n_snapshots
    )
    return (
        inner_wf.SelectUncorrelatedSnapshots.outputs.snapshots,
        inner_wf.SelectUncorrelatedSnapshots.outputs.statistical_inefficiency,
        inner_wf.SelectUncorrelatedSnapshots.outputs.n_discarded,
    )


wf = Workflow("fep_niti_meam_to_grace")
wf.storage_enabled = True

wf.GRACE = GRACE()

wf.Upstream_1473 = Upstream_1473(
    n_snapshots=100,
    working_directory="niti_b19prime_npt_300K",
    store=True,
    type_filter="meam",
    name_filter="Ko-W-S Ni-Ti",
    repeat_x=5,
    repeat_y=4,
    repeat_z=3,
    n_ionic_steps=100000,
    pressure=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    partition="s.cmmg",
    run_time_max=3600,
    pysqa_config_directory="/cmmc/u/system/SLES12/soft/pyiron/dev/pyiron-resources-cmmc/queues",
    cache_directory="/u/neugebau/cache_slurm",
)

wf.StaticEnergy = StaticEnergy(engine=wf.GRACE)

wf.IterToDataFrame = IterToDataFrame(
    node=wf.StaticEnergy,
    input_label="structure",
    values=wf.Upstream_1473.outputs.snapshots,
    debug=False,
    executor=None,
    store=True,
)

wf.CollectEnergies = CollectEnergies(
    snapshots=wf.Upstream_1473.outputs.snapshots, table=wf.IterToDataFrame
)

wf.FreeEnergyPerturbation = FreeEnergyPerturbation(
    e_reference=wf.CollectEnergies.outputs.e_reference,
    e_target=wf.CollectEnergies.outputs.e_target,
    temperature=300.0,
)

wf.PlotFepDiagnostics = PlotFepDiagnostics(
    e_reference=wf.CollectEnergies.outputs.e_reference,
    e_target=wf.CollectEnergies.outputs.e_target,
    temperature=300.0,
)
