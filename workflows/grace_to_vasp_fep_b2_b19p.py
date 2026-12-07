"""Free-energy perturbation from GRACE to VASP for B2 (cubic) and B19' (martensite) NiTi.

MEAM turned out to be a poor reference for a perturbation to DFT: the
distribution of E_VASP - E_MEAM is far too broad.  GRACE reproduces the VASP
energies of the same configurations to about 1.5 meV/atom, so each phase is
sampled with GRACE instead:

1. independent NPT replicas (one Slurm job and one core each, seeded velocities,
   fully flexible cell) of a perfect supercell give the snapshots;
   `PlotSamplingTrace` shows whether they equilibrated and whether the cell kept
   its shape (B2 is mechanically unstable at low temperature and may transform);
2. every snapshot is recomputed with VASP;
3. `FreeEnergyPerturbation` of the GRACE -> VASP energy differences gives the
   correction per phase, `FepPerAtom` puts both phases on a per-atom scale, and
   the last node subtracts them (B19' minus B2).

A constant energy offset between GRACE and VASP is part of each correction and
cancels in the difference only if it is the same for both phases.
"""

from aiflow.core import Workflow, group_node

from aiflow_nodes.atomistic.engine.ase import GraceNPTSnapshots
from aiflow_nodes.atomistic.property.sampling import (
    CollectEnergies,
    CombineReplicas,
    FepPerAtom,
    FreeEnergyPerturbation,
    PlotFepDiagnostics,
    PlotSamplingTrace,
    ReplicaSeeds,
)
from aiflow_nodes.atomistic.structure.build_intermetallic import (
    BinaryB2Bulk,
    BinaryB19PrimeBulk,
)
from aiflow_nodes.atomistic.structure.transform import RepeatXYZ
from aiflow_nodes.controls import IterToDataFrame
from aiflow_nodes.executors import SlurmExecutor
from aiflow_nodes.math_utils import Subtract

# ── Group node factory: one VASP single point (as in the earlier VASP runs) ──


@group_node("energy_last")
def VaspStatic(
    smearing_width,
    working_directory,
    structure=None,
    energy_cutoff=400.0,
    kpoints=None,
    smearing_type="gaussian",
    ncore=None,
    kpar=None,
    lwave=None,
    lcharg=None,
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
        value3=lcharg,
        key4="LCHARG",
        value4=".FALSE.",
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


wf = Workflow("grace_to_vasp_fep_b2_b19p")
wf.storage_enabled = True

PYSQA_CONFIG = "/cmmc/u/system/SLES12/soft/pyiron/dev/pyiron-resources-cmmc/queues"
POTCAR_LIB = "/cmmc/u/system/SLES12/soft/pyiron/dev/pyiron-resources-cmmc/vasp/potentials/potpaw_PBE"

# GRACE on a CPU scales poorly with threads (8 cores are only ~2x one core), so
# every trajectory gets one core and the replicas run side by side.
wf.SlurmExecutor_md = SlurmExecutor(
    partition="s.cmmg",
    run_time_max=14400,
    memory_max=20,
    threads_per_core=1,
    pysqa_config_directory=PYSQA_CONFIG,
    cache_directory="/u/neugebau/cache_slurm",
)

wf.SlurmExecutor_vasp = SlurmExecutor(
    partition="s.cmmg",
    run_time_max=7200,
    threads_per_core=40,
    pysqa_config_directory=PYSQA_CONFIG,
    cache_directory="/u/neugebau/cache_slurm",
)

# ── B2 (cubic austenite), 3x3x3 = 54 atoms ──────────────────────────────────────────────

wf.BinaryB2Bulk_b2 = BinaryB2Bulk()

wf.RepeatXYZ_b2 = RepeatXYZ(
    structure=wf.BinaryB2Bulk_b2, repeat_x=3, repeat_y=3, repeat_z=3
)

wf.ReplicaSeeds_b2 = ReplicaSeeds(n_replicas=10, first_seed=0)

# 3 snapshots per replica, 1 ps apart, after 4 ps of equilibration (2 fs steps)
wf.GraceNPTSnapshots_b2 = GraceNPTSnapshots(
    structure=wf.RepeatXYZ_b2,
    model="GRACE-2L-OMAT-medium-base",
    temperature=300.0,
    pressure=0.0,
    timestep_fs=2.0,
    n_equilibration=2000,
    n_snapshots=3,
    snapshot_interval=500,
    tdamp_fs=100.0,
    pdamp_fs=500.0,
    trace_interval=50,
)

wf.IterToDataFrame_md_b2 = IterToDataFrame(
    node=wf.GraceNPTSnapshots_b2,
    input_label="seed",
    values=wf.ReplicaSeeds_b2,
    debug=False,
    executor=wf.SlurmExecutor_md,
    store=True,
)

wf.CombineReplicas_b2 = CombineReplicas(
    table=wf.IterToDataFrame_md_b2,
    snapshots_column="snapshots",
    trace_column="trace",
)

wf.PlotSamplingTrace_b2 = PlotSamplingTrace(
    trace=wf.CombineReplicas_b2.outputs.trace,
    n_equilibration=2000,
    angle_tolerance=3.0,
    shape_tolerance=0.05,
)

wf.VaspStatic_b2 = VaspStatic(
    structure="NotData",
    kpoints="2 2 2",
    smearing_type="methfessel-paxton",
    working_directory=None,
    ncore="4",
    kpar="2",
    lwave=".FALSE.",
    lcharg=".FALSE.",
    potcar_lib_path=POTCAR_LIB,
)

wf.IterToDataFrame_vasp_b2 = IterToDataFrame(
    node=wf.VaspStatic_b2,
    input_label="structure",
    values=wf.CombineReplicas_b2.outputs.snapshots,
    debug=False,
    executor=wf.SlurmExecutor_vasp,
    store=True,
)

# reference = the GRACE energy of each snapshot, target = VASP
wf.CollectEnergies_b2 = CollectEnergies(
    snapshots=wf.CombineReplicas_b2.outputs.snapshots,
    table=wf.IterToDataFrame_vasp_b2,
    energy_column="energy_last",
)

wf.FreeEnergyPerturbation_b2 = FreeEnergyPerturbation(
    e_reference=wf.CollectEnergies_b2.outputs.e_reference,
    e_target=wf.CollectEnergies_b2.outputs.e_target,
    temperature=300.0,
)

wf.PlotFepDiagnostics_b2 = PlotFepDiagnostics(
    e_reference=wf.CollectEnergies_b2.outputs.e_reference,
    e_target=wf.CollectEnergies_b2.outputs.e_target,
    temperature=300.0,
)

wf.FepPerAtom_b2 = FepPerAtom(
    delta_g=wf.FreeEnergyPerturbation_b2.outputs.delta_g,
    delta_g_error=wf.FreeEnergyPerturbation_b2.outputs.delta_g_error,
    snapshots=wf.CombineReplicas_b2.outputs.snapshots,
)

# ── B19' (monoclinic martensite), 3x2x2 = 48 atoms ──────────────────────────────────────────────

wf.BinaryB19PrimeBulk_b19p = BinaryB19PrimeBulk()

wf.RepeatXYZ_b19p = RepeatXYZ(
    structure=wf.BinaryB19PrimeBulk_b19p, repeat_x=3, repeat_y=2, repeat_z=2
)

wf.ReplicaSeeds_b19p = ReplicaSeeds(n_replicas=10, first_seed=0)

# 3 snapshots per replica, 1 ps apart, after 4 ps of equilibration (2 fs steps)
wf.GraceNPTSnapshots_b19p = GraceNPTSnapshots(
    structure=wf.RepeatXYZ_b19p,
    model="GRACE-2L-OMAT-medium-base",
    temperature=300.0,
    pressure=0.0,
    timestep_fs=2.0,
    n_equilibration=2000,
    n_snapshots=3,
    snapshot_interval=500,
    tdamp_fs=100.0,
    pdamp_fs=500.0,
    trace_interval=50,
)

wf.IterToDataFrame_md_b19p = IterToDataFrame(
    node=wf.GraceNPTSnapshots_b19p,
    input_label="seed",
    values=wf.ReplicaSeeds_b19p,
    debug=False,
    executor=wf.SlurmExecutor_md,
    store=True,
)

wf.CombineReplicas_b19p = CombineReplicas(
    table=wf.IterToDataFrame_md_b19p,
    snapshots_column="snapshots",
    trace_column="trace",
)

wf.PlotSamplingTrace_b19p = PlotSamplingTrace(
    trace=wf.CombineReplicas_b19p.outputs.trace,
    n_equilibration=2000,
    angle_tolerance=3.0,
    shape_tolerance=0.05,
)

wf.VaspStatic_b19p = VaspStatic(
    structure="NotData",
    kpoints="2 2 2",
    smearing_type="methfessel-paxton",
    working_directory=None,
    ncore="4",
    kpar="2",
    lwave=".FALSE.",
    lcharg=".FALSE.",
    potcar_lib_path=POTCAR_LIB,
)

wf.IterToDataFrame_vasp_b19p = IterToDataFrame(
    node=wf.VaspStatic_b19p,
    input_label="structure",
    values=wf.CombineReplicas_b19p.outputs.snapshots,
    debug=False,
    executor=wf.SlurmExecutor_vasp,
    store=True,
)

# reference = the GRACE energy of each snapshot, target = VASP
wf.CollectEnergies_b19p = CollectEnergies(
    snapshots=wf.CombineReplicas_b19p.outputs.snapshots,
    table=wf.IterToDataFrame_vasp_b19p,
    energy_column="energy_last",
)

wf.FreeEnergyPerturbation_b19p = FreeEnergyPerturbation(
    e_reference=wf.CollectEnergies_b19p.outputs.e_reference,
    e_target=wf.CollectEnergies_b19p.outputs.e_target,
    temperature=300.0,
)

wf.PlotFepDiagnostics_b19p = PlotFepDiagnostics(
    e_reference=wf.CollectEnergies_b19p.outputs.e_reference,
    e_target=wf.CollectEnergies_b19p.outputs.e_target,
    temperature=300.0,
)

wf.FepPerAtom_b19p = FepPerAtom(
    delta_g=wf.FreeEnergyPerturbation_b19p.outputs.delta_g,
    delta_g_error=wf.FreeEnergyPerturbation_b19p.outputs.delta_g_error,
    snapshots=wf.CombineReplicas_b19p.outputs.snapshots,
)

# ── Headline number: correction of B19' minus correction of B2 (meV/atom) ───

wf.Subtract = Subtract(
    x=wf.FepPerAtom_b19p.outputs.dg_mev_atom, y=wf.FepPerAtom_b2.outputs.dg_mev_atom
)
