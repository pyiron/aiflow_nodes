"""ASSYST training set of intact water molecules for a machine-learning potential.

Random symmetric molecular crystals of H2O (pyxtal, via ASSYST) are relaxed with
the ACE water potential (or a GRACE model) at constant volume and fully, perturbed with rigid-molecule rattles and
strains, combined into one set, labelled with it and saved with energies and forces.

The sizes below are small so that the workflow runs in minutes; for a real
training set use e.g. max_ion=8 and samples=5. max_structures stops the
sampling after the composition that exceeds it, so keep it above the total.
"""

from aiflow.core import Workflow
from aiflow.core.stdlib.utilities import GetItem

from aiflow_nodes.atomistic.assyst2.molecules import (
    EnergyPerMolecule,
    IsolatedMoleculeEnergy,
    KeepIntactWater,
    RattleMolecules,
    StretchMolecules,
)
from aiflow_nodes.atomistic.assyst2.structures import (
    CombineStructureSets,
    ElementInput,
    FilterLabelledStructures,
    SaveLabelledStructures,
    SpaceGroupSampling,
)
from aiflow_nodes.atomistic.calculator.ase import (
    GenericOptimizerSettings,
    MapCalculatorOnStructures,
    Relax,
    Static,
)
from aiflow_nodes.atomistic.engine.mlip import MLIPEngine
from aiflow_nodes.atomistic.structure.view import Plot3d
from aiflow_nodes.dataframe import GetColumnFromDataFrame
from aiflow_nodes.plotting import Histogram, InputPlotOptions

wf = Workflow("water_assyst")

# Compositions: Z = 1 ... 4 water molecules per cell
wf.Molecules = ElementInput(element="H2O", min_ion=1, max_ion=4)

# The potential for relaxation and labelling: the revPBE-D3 ACE potential for water
# of Ibrahim et al. (arXiv:2601.12947, https://doi.org/10.5281/zenodo.18291473);
# the path is relative to the working directory. For a GRACE foundation model use
# MLIPEngine(model="GRACE-FS-OAM") instead.
wf.Engine = MLIPEngine(
    model="ACE",
    ace_potential_file="ACE_water_revPBE-D3_potential/interim_potential_ladder_step_1.yace",
)

wf.VolumeSettings = GenericOptimizerSettings()
wf.FullSettings = GenericOptimizerSettings(max_steps=1000)

# Calculator templates; the structure is set by MapCalculatorOnStructures
wf.Static = Static(structure="NotData", engine=wf.Engine)
wf.Static.inputs.add(
    "store", port_type=bool, default=False, value=False, has_explicit_default=True
)

wf.RelaxVolume = Relax(
    structure="NotData", engine=wf.Engine, opt_parameters=wf.VolumeSettings
)
wf.RelaxVolume.inputs.add(
    "store", port_type=bool, default=False, value=False, has_explicit_default=True
)

wf.RelaxFull = Relax(
    structure="NotData",
    engine=wf.Engine,
    opt_parameters=wf.FullSettings,
    opt_mode="full",
)
wf.RelaxFull.inputs.add(
    "store", port_type=bool, default=False, value=False, has_explicit_default=True
)

# Stage 1: random symmetric crystals of intact H2O molecules
wf.SpaceGroupSampling = SpaceGroupSampling(
    elements=wf.Molecules, max_structures=1000, molecular=True
)
wf.SpaceGroupSampling.inputs.add(
    "store", port_type=bool, default=False, value=True, has_explicit_default=True
)

# Stage 2: constant-volume relaxation; stage 3: full relaxation
wf.VolumeRelaxed = MapCalculatorOnStructures(
    structures=wf.SpaceGroupSampling, calculator=wf.RelaxVolume, store_structures=True
)
wf.VolumeRelaxed.inputs.add(
    "store", port_type=bool, default=False, value=True, has_explicit_default=True
)

wf.FullyRelaxed = MapCalculatorOnStructures(
    structures=wf.SpaceGroupSampling, calculator=wf.RelaxFull, store_structures=True
)
wf.FullyRelaxed.inputs.add(
    "store", port_type=bool, default=False, value=True, has_explicit_default=True
)

wf.VolumeRelaxedColumn = GetColumnFromDataFrame(
    df=wf.VolumeRelaxed, column_name="structure"
)
wf.FullyRelaxedColumn = GetColumnFromDataFrame(
    df=wf.FullyRelaxed, column_name="structure"
)

# Relaxation can break molecules apart; keep only structures with intact H2O
wf.VolumeRelaxedStructures = KeepIntactWater(structures=wf.VolumeRelaxedColumn)
wf.FullyRelaxedStructures = KeepIntactWater(structures=wf.FullyRelaxedColumn)

# Stages 4 and 5: rigid-molecule perturbations of the fully relaxed crystals
wf.Rattle = RattleMolecules(
    structures=wf.FullyRelaxedStructures, sigma=0.2, angle=0.2, samples=2
)
wf.Stretch = StretchMolecules(
    structures=wf.FullyRelaxedStructures, hydro=0.1, shear=0.05, samples=2
)

# Combine all stages into the training set and label it
wf.TrainingSet = CombineStructureSets(
    spacegroups=wf.SpaceGroupSampling,
    volume_relax=wf.VolumeRelaxedStructures,
    full_relax=wf.FullyRelaxedStructures,
    rattle=wf.Rattle,
    stretch=wf.Stretch,
)

wf.Labels = MapCalculatorOnStructures(
    structures=wf.TrainingSet,
    calculator=wf.Static,
    t_forces=True,
    t_stress=True,
    store_structures=True,
)
wf.Labels.inputs.add(
    "store", port_type=bool, default=False, value=True, has_explicit_default=True
)

# Optional: drop the strongly compressed or strained tail. Both limits are off, so
# all structures are kept; e.g. max_energy_above_min=0.5 (eV/atom above the
# lowest) and max_force=5.0 (eV/Å, largest atomic force) remove the extremes.
wf.Filtered = FilterLabelledStructures(
    df=wf.Labels, max_energy_above_min=None, max_force=None
)

# Save structures with energies and forces, ready for fitting (see water_ace_fit)
wf.SaveLabelledStructures = SaveLabelledStructures(
    df=wf.Filtered, filename="water_assyst_training_set"
)

# Energy per water molecule, so that cells of different size are comparable;
# the dashed line marks the energy of one isolated, relaxed molecule
wf.Energies = EnergyPerMolecule(df=wf.Filtered)
wf.IsolatedWater = IsolatedMoleculeEnergy(engine=wf.Engine, molecule="H2O")
wf.PlotOptions = InputPlotOptions(legend_label="energy per H2O")
wf.Histogram = Histogram(
    x=wf.Energies,
    options=wf.PlotOptions,
    vline=wf.IsolatedWater,
    vline_label="isolated H2O molecule",
)

# Inspect an individual structure of the training set (change `index`)
wf.Structure = GetItem(obj=wf.TrainingSet, index=0)
wf.Plot3d = Plot3d(structure=wf.Structure, particle_size=2)
