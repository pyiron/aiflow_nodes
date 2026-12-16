"""Linear ACE potential for water, fitted to the ASSYST set of ``water_assyst``.

Reads the labelled structures (reference energies and forces) saved by
``water_assyst``, fits a linear ACE (pyace) on a training split, reports
energy and force errors on the training and test splits, and saves the
potential as ``.yaml`` and ``.yace`` in ``Linear_ace_potentials/``.

Run ``water_assyst`` first, or point ``file_path`` to the dataset.
"""

from aiflow.core import Workflow

from aiflow_nodes.atomistic.ml_potentials.fitting.linearfit import (
    ParameterizePotentialConfig,
    PlotEnergyFittingCurve,
    PlotForcesFittingCurve,
    PredictEnergiesAndForces,
    ReadPickledDatasetAsDataframe,
    RunLinearFit,
    SavePotential,
    SplitTrainingAndTesting,
)

wf = Workflow("water_ace_fit")

wf.ReadPickledDatasetAsDataframe = ReadPickledDatasetAsDataframe(
    file_path="water_assyst_training_set.pckl.gz",
    compression="gzip",
)

wf.SplitTrainingAndTesting = SplitTrainingAndTesting(
    data_df=wf.ReadPickledDatasetAsDataframe, training_frac=0.8
)

# Basis size and cutoff (Å). 100 functions per element suits ~650 structures; a
# larger basis needs a larger dataset (it overfits a few hundred structures)
wf.ParameterizePotentialConfig = ParameterizePotentialConfig(
    nrad_max=(15, 6, 4, 1),
    l_max=(0, 6, 5, 1),
    number_of_functions_per_element=100,
    rcut=6.0,
)

wf.RunLinearFit = RunLinearFit(
    potential_config=wf.ParameterizePotentialConfig,
    df_train=wf.SplitTrainingAndTesting.outputs.df_training,
    df_test=wf.SplitTrainingAndTesting.outputs.df_testing,
)
wf.RunLinearFit.inputs.add(
    "store", port_type=bool, default=False, value=True, has_explicit_default=True
)

wf.SavePotential = SavePotential(basis=wf.RunLinearFit, filename="water_ace")

wf.PredictEnergiesAndForces = PredictEnergiesAndForces(
    basis=wf.RunLinearFit,
    df_train=wf.SplitTrainingAndTesting.outputs.df_training,
    df_test=wf.SplitTrainingAndTesting.outputs.df_testing,
)

wf.PlotEnergyFittingCurve = PlotEnergyFittingCurve(
    data_dict=wf.PredictEnergiesAndForces
)
wf.PlotForcesFittingCurve = PlotForcesFittingCurve(
    data_dict=wf.PredictEnergiesAndForces
)
