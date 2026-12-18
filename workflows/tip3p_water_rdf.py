"""Pair correlation functions of liquid TIP3P water, from an MD run.

A realistic reference for the pair correlation nodes: the same nodes that
analyse the ASSYST structures in ``water_assyst`` are applied to uncorrelated
snapshots of liquid water at 300 K, whose structure is well known (the first
O-O peak of TIP3P is at about 2.8 Å).

- ``MD``: LAMMPS MD of bulk TIP3P water, NPT at 1 atm
- ``Snapshots``: frames after the equilibration, at least ``spacing`` ps apart
- ``PairCorrelations``: O-O, O-H and H-H g(r) between different molecules
- ``PairCorrelationMap``: 2D map around a molecule, in the frame of that molecule

Needs LAMMPS; set ``ASE_LAMMPSRUN_COMMAND`` to its command if ``lmp_mpi`` is
not on the path. The run takes about 15 minutes; shorten ``n_steps`` to try it.
"""

from aiflow.core import Workflow

from aiflow_nodes.atomistic.assyst2.water import (
    PairCorrelationMap,
    PairCorrelationPlots,
)
from aiflow_nodes.atomistic.calculator.data import OutputCalcMD
from aiflow_nodes.atomistic.water_md import MDSnapshots, TIP3PWaterMD
from aiflow_nodes.plotting import Plot

TIME_STEP = 0.5  # fs; the model is flexible, so the step has to be short

wf = Workflow("tip3p_water_rdf")

# 100 ps in 200 000 steps; a frame every 1000 steps = 0.5 ps
wf.MD = TIP3PWaterMD(
    n_molecules=343,
    temperature=300.0,
    n_steps=200_000,
    time_step=TIME_STEP,
    n_print=1000,
)

# the lattice start melts within the first picoseconds; 2 ps is longer than the
# structure of the liquid remembers, so the snapshots are independent
wf.Snapshots = MDSnapshots(
    md=wf.MD, time_step=TIME_STEP, equilibration=20.0, spacing=2.0
)

wf.PairCorrelations = PairCorrelationPlots(df=wf.Snapshots)

wf.PairCorrelationMap = PairCorrelationMap(df=wf.Snapshots)

# check the equilibration: the volume of the cell has to level off
wf.Output = OutputCalcMD(input=wf.MD)

wf.Volume = Plot(y=wf.Output.outputs.volumes)
