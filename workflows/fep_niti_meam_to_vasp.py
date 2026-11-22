"""
Free-energy perturbation from a MEAM potential to VASP (PBE) for B19' NiTi.

**Stage 1, convergence** — three MEAM snapshots are recomputed with VASP at several
energy cutoffs and k-meshes. `PlotDftConvergence` shows whether the setting changes
how ΔE = E_VASP − E_MEAM varies between snapshots, which is what the FEP depends on.

**Stage 2, production** — all snapshots with the settings chosen from stage 1
(`VaspStatic_production`), followed by `FreeEnergyPerturbation` and its diagnostics.

"""

from aiflow.core import Workflow, group_node

from aiflow_nodes.atomistic.property.sampling import (
    CollectEnergies,
    ConvergenceGrid,
    FreeEnergyPerturbation,
    PlotDftConvergence,
    PlotFepDiagnostics,
)
from aiflow_nodes.controls import IterToDataFrame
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


@group_node("energy_last")
def VaspStatic(
    structure,
    energy_cutoff,
    kpoints,
    smearing_type,
    smearing_width,
    working_directory,
    ncore,
    kpar,
    lwave,
    lcharg,
    potcar_lib_path="",
):
    from aiflow.core import Workflow

    from aiflow_nodes.atomistic.calculator.data import AdditionalInputFlags, InputSCF
    from aiflow_nodes.atomistic.calculator.output import GetEnergyLast
    from aiflow_nodes.atomistic.engine.vasp_new import (
        CreateVaspInputResources,
        MergeVaspInput,
        ParseVaspOutput,
        RunVaspCalculation,
    )

    inner_wf = Workflow("VaspStatic")
    inner_wf.scf = InputSCF(
        kpoints=kpoints,
        energy_cutoff=energy_cutoff,
        smearing_type=smearing_type,
        smearing_width=smearing_width,
    )
    inner_wf.specific_inputs = AdditionalInputFlags(
        key1="NCORE",
        value1=ncore,
        key2="KPAR",
        value2=kpar,
        key3="LWAVE",
        value3=lwave,
        key4="LCHARG",
        value4=lcharg,
    )
    inner_wf.calc = MergeVaspInput(
        scf=inner_wf.scf, specific_inputs=inner_wf.specific_inputs
    )
    inner_wf.CreateVaspInputResources = CreateVaspInputResources(
        structure=structure,
        calc=inner_wf.calc,
        potcar_lib_path=potcar_lib_path,
        working_directory=working_directory,
    )
    inner_wf.RunVaspCalculation = RunVaspCalculation(
        io_bundle=inner_wf.CreateVaspInputResources, debug=False
    )
    inner_wf.ParseVaspOutput = ParseVaspOutput(
        io_bundle=inner_wf.RunVaspCalculation.outputs.io_bundle
    )
    inner_wf.GetEnergyLast = GetEnergyLast(
        calculator=inner_wf.ParseVaspOutput.outputs.out, store=False
    )
    return inner_wf.GetEnergyLast.outputs.energy_last


wf = Workflow("fep_niti_meam_to_vasp")
wf.storage_enabled = True

wf.SlurmExecutor = SlurmExecutor(
    partition="s.cmmg",
    run_time_max=3600,
    threads_per_core=40,
    pysqa_config_directory="/cmmc/u/system/SLES12/soft/pyiron/dev/pyiron-resources-cmmc/queues",
    cache_directory="/u/neugebau/cache_slurm",
)

wf.Upstream_1473 = Upstream_1473(
    n_snapshots=30,
    working_directory="niti_b19prime_npt_300K_48atoms",
    store=True,
    type_filter="meam",
    name_filter="Ko-W-S Ni-Ti",
    repeat_x=3,
    repeat_y=2,
    repeat_z=2,
    n_ionic_steps=100000,
    pressure=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    partition="s.cmmg",
    run_time_max=3600,
    pysqa_config_directory="/cmmc/u/system/SLES12/soft/pyiron/dev/pyiron-resources-cmmc/queues",
    cache_directory="/u/neugebau/cache_slurm",
)

wf.VaspStatic_convergence = VaspStatic(
    smearing_type="methfessel-paxton",
    smearing_width=0.2,
    working_directory=None,
    ncore="4",
    kpar="2",
    lwave=".FALSE.",
    lcharg=".FALSE.",
    potcar_lib_path="/cmmc/u/system/SLES12/soft/pyiron/dev/pyiron-resources-cmmc/vasp/potentials/potpaw_PBE",
)

wf.VaspStatic_production = VaspStatic(
    energy_cutoff=500.0,
    kpoints="3 3 3",
    smearing_type="methfessel-paxton",
    smearing_width=0.2,
    working_directory=None,
    ncore="4",
    kpar="2",
    lwave=".FALSE.",
    lcharg=".FALSE.",
    potcar_lib_path="/cmmc/u/system/SLES12/soft/pyiron/dev/pyiron-resources-cmmc/vasp/potentials/potpaw_PBE",
)

wf.ConvergenceGrid = ConvergenceGrid(
    snapshots=wf.Upstream_1473.outputs.snapshots,
    energy_cutoffs=[400.0, 500.0, 600.0],
    kpoints_list=["2 2 2", "3 3 3", "4 4 4"],
    base_energy_cutoff=500.0,
    base_kpoints="3 3 3",
)

wf.IterToDataFrame_production = IterToDataFrame(
    node=wf.VaspStatic_production,
    input_label="structure",
    values=wf.Upstream_1473.outputs.snapshots,
    debug=False,
    executor=wf.SlurmExecutor,
    store=True,
)

wf.IterToDataFrame_convergence = IterToDataFrame(
    node=wf.VaspStatic_convergence,
    input_label="structure,energy_cutoff,kpoints",
    values=wf.ConvergenceGrid,
    debug=False,
    executor=wf.SlurmExecutor,
    store=True,
)

wf.CollectEnergies = CollectEnergies(
    snapshots=wf.Upstream_1473.outputs.snapshots,
    table=wf.IterToDataFrame_production,
    energy_column="energy_last",
)

wf.PlotDftConvergence = PlotDftConvergence(
    table=wf.IterToDataFrame_convergence, base_energy_cutoff=500.0, base_kpoints="3 3 3"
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
