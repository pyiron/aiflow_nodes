"""
ASSYST training set of intact water molecules for a machine-learning potential.

Random symmetric molecular crystals of H2O (pyxtal, via ASSYST) are relaxed with
the ACE water potential (or a GRACE model) at constant volume and fully, perturbed
with rigid-molecule rattles and strains, combined into one set, labelled with the
same potential and saved with energies and forces.

The stages are group nodes (see ``aiflow_nodes.atomistic.assyst2.water``):

- ``Assyst``: sample, relax and perturb the crystals
- ``Labelled``: energies, forces and stresses, optionally filtered
- ``EnergyHistogram``, ``PairCorrelations``, ``PairCorrelationMap``,
  ``StructureViewer``: inspect the result

The sizes below are small so that the workflow runs in minutes; for a real
training set use e.g. max_ion=8 and samples=5. max_structures stops the
sampling after the composition that exceeds it, so keep it above the total.
"""

from aiflow.core import Workflow

from aiflow_nodes.atomistic.assyst2.structures import SaveLabelledStructures
from aiflow_nodes.atomistic.assyst2.water import (
    AssystWaterCrystals,
    EnergyHistogram,
    LabelStructures,
    PairCorrelationMap,
    PairCorrelationPlots,
    ViewStructure,
)
from aiflow_nodes.atomistic.engine.mlip import MLIPEngine

wf = Workflow("water_assyst")
wf.storage_enabled = True

# The potential for relaxation and labelling: a GRACE model or an ACE file
wf.Engine = MLIPEngine(
    model="ACE",
    ace_potential_file="~/Downloads/ACE_water_revPBE-D3_potential/interim_potential_ladder_step_1.yace",
)

wf.Assyst = AssystWaterCrystals(engine=wf.Engine, max_ion=4, max_structures=100)

# Optional: max_energy_above_min (eV/atom) and max_force (eV/Å) drop extreme structures
wf.Labelled = LabelStructures(structures=wf.Assyst, engine=wf.Engine)

wf.SaveLabelledStructures = SaveLabelledStructures(
    df=wf.Labelled, filename="water_assyst_training_set"
)

wf.EnergyHistogram = EnergyHistogram(df=wf.Labelled, engine=wf.Engine)

wf.PairCorrelations = PairCorrelationPlots(df=wf.Labelled)

wf.PairCorrelationMap = PairCorrelationMap(df=wf.Labelled)

wf.StructureViewer = ViewStructure(structures=wf.Assyst)
