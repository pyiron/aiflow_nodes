"""
PROD: MD equilibration of a bulk crystal at a given temperature (LAMMPS)
========================================================================
Repeats MD segments with the existing (non-modular) LAMMPS chain until the
drift of every monitored series is below a threshold (2026-11-18).

  Bulk (cubic) -> Repeat -> potential
  -> WhileLoop over MDEquilibrationSegment (one SLURM job per segment):
       segment_NNNN/: CreateLammpsStructure -> CreateLammpsMDInput
       (first segment: from the crystal, velocities drawn at TEMPERATURE;
       later segments: read_restart of the previous segment's restart file)
       -> RunLammpsBase -> ParseLammpsOutput -> MDSegmentSeries
     condition: ProceedWhileDrifting on temperature, potential energy, box
     lengths a, b, c and pressures Pxx, Pyy, Pzz.

Drift is checked periodically within each segment: per window of WINDOW
frames (relative drift = fractional change over the window, from a linear
fit), and a series is settled when its last WINDOWS_REQUIRED windows are
within THRESHOLD. So the steep first few hundred steps don't count.

Thermal noise sets a lower limit on a measurable drift: about
sigma * sqrt(12 / WINDOW) relative to the mean, per window. For a few
hundred atoms that is percent-level for T and ~0.1 GPa for the pressures, so
THRESHOLD and PRESSURE_FLOOR must sit above it (check the drifts that
ProceedWhileDrifting prints after the first run). on_max="stop" ends the loop
after MAX_SEGMENTS instead of raising.

Use a fresh RUN_DIR / cache per run (executorlib replays cached results,
failed ones too).
"""

from aiflow.core import Workflow
from aiflow.core.stdlib import GetAttribute, SlurmExecutor

from aiflow_nodes.atomistic.calculator.data import InputCalcMD
from aiflow_nodes.atomistic.engine.lammps import ListPotentials
from aiflow_nodes.atomistic.structure.build import Bulk
from aiflow_nodes.atomistic.structure.transform import Repeat
from aiflow_nodes.controls import pick_element
from aiflow_nodes.controls_loops import WhileLoop
from aiflow_nodes.MDEquilibrationNodes import (
    ConcatSegmentSeries,
    MDEquilibrationSegment,
    ProceedWhileDrifting,
)
from aiflow_nodes.plotting import InputPlotOptions, MergePlots, Plot

wf = Workflow("PROD_md_equilibration")
wf.storage_enabled = True

wf.Bulk = Bulk(name="Al", cubic=True)

wf.Drift = ProceedWhileDrifting(threshold=0.05, window=25, pressure_floor=1.0)

wf.MDInput = InputCalcMD(pressure=0.0)

wf.OptionsE = InputPlotOptions(
    title="Potential energy [eV] vs time [ps]",
    color="k",
    symbol=".",
    legend_label="E_pot",
)

wf.OptionsLx = InputPlotOptions(symbol=".", legend_label="Lx [A]")

wf.OptionsLy = InputPlotOptions(symbol=".", legend_label="Ly [A]")

wf.OptionsLz = InputPlotOptions(symbol=".", legend_label="Lz [A]")

wf.OptionsPxx = InputPlotOptions(symbol=".", legend_label="Pxx [GPa]")

wf.OptionsPyy = InputPlotOptions(symbol=".", legend_label="Pyy [GPa]")

wf.OptionsPzz = InputPlotOptions(symbol=".", legend_label="Pzz [GPa]")

wf.OptionsT = InputPlotOptions(
    title="Temperature [K] vs time [ps]", color="r", symbol=".", legend_label="T"
)

wf.SlurmExecutor = SlurmExecutor(
    partition="s.cmmg",
    run_time_max=3600,
    threads_per_core=4,
    pysqa_config_directory="/cmmc/u/system/SLES12/soft/pyiron/dev/pyiron-resources-cmmc/queues",
    cache_directory="./cache_PROD_md_equilibration_1",
    job_name="PROD_md_eq_segment",
)

wf.Repeat = Repeat(structure=wf.Bulk, repeat_scalar=5)

wf.TimeStep = GetAttribute(obj=wf.MDInput, attr="time_step")

wf.ListPotentials = ListPotentials(structure=wf.Repeat)

wf.pick_element = pick_element(lst=wf.ListPotentials, index=0)

wf.Segment = MDEquilibrationSegment(
    structure=wf.Repeat,
    potential=wf.pick_element,
    calc_md=wf.MDInput,
    run_root="/cmmc/ptmp/sanand/testruns_MD_loop",
    read_restart_filename="",
    lmp_command="/cmmc/ptmp/pyironhb/mambaforge/envs/pyiron_mpie_cmti_2026-11-17/bin/mpiexec -n 4 --oversubscribe /cmmc/ptmp/pyironhb/mambaforge/envs/pyiron_mpie_cmti_2026-11-17/bin/lmp_mpi -in lmp.in",
    cores=4,
)

wf.EquilibrationLoop = WhileLoop(
    body=wf.Segment,
    condition=wf.Drift,
    carry="restart_file -> read_restart_filename, segment_next -> segment",
    record="temperatures, energies, box_lengths, pressures, steps, working_directory, restart_file",
    max_iterations=20,
    on_max="stop",
    executor_for_body=wf.SlurmExecutor,
    store=True,
)

wf.Series = ConcatSegmentSeries(
    history=wf.EquilibrationLoop.outputs.history, time_step=wf.TimeStep
)

wf.PlotTemperature = Plot(
    y=wf.Series.outputs.temperature, x=wf.Series.outputs.time, options=wf.OptionsT
)

wf.PlotEnergy = Plot(
    y=wf.Series.outputs.energy, x=wf.Series.outputs.time, options=wf.OptionsE
)

wf.Pxx = Plot(y=wf.Series.outputs.Pxx, x=wf.Series.outputs.time, options=wf.OptionsPxx)

wf.Pyy = Plot(y=wf.Series.outputs.Pyy, x=wf.Series.outputs.time, options=wf.OptionsPyy)

wf.Pzz = Plot(y=wf.Series.outputs.Pzz, x=wf.Series.outputs.time, options=wf.OptionsPzz)

wf.Lx = Plot(y=wf.Series.outputs.Lx, x=wf.Series.outputs.time, options=wf.OptionsLx)

wf.Ly = Plot(y=wf.Series.outputs.Ly, x=wf.Series.outputs.time, options=wf.OptionsLy)

wf.Lz = Plot(y=wf.Series.outputs.Lz, x=wf.Series.outputs.time, options=wf.OptionsLz)

wf.PlotPressures = MergePlots(
    figures=["fig1", "fig2", "fig3"], fig1=wf.Pxx, fig2=wf.Pyy, fig3=wf.Pzz
)

wf.PlotBoxLengths = MergePlots(
    figures=["fig1", "fig2", "fig3"], fig1=wf.Lx, fig2=wf.Ly, fig3=wf.Lz
)
