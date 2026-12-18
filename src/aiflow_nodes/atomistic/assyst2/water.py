"""Group nodes that bundle the stages of the ASSYST workflow for water.

Each group replaces a dozen or so nodes of ``workflows/water_assyst.py`` by one
node with a few named ports, and can be reused on its own.

Groups are not nested: aiflow does not hand a node-valued input (such as an
engine) through two levels of groups.
"""

from aiflow.core import group_node


@group_node("training_set")
def AssystWaterCrystals(
    engine,
    max_ion: int = 4,
    max_structures: int = 100,
    sigma: float = 0.2,
    angle: float = 0.2,
    hydro: float = 0.1,
    shear: float = 0.05,
    samples: int = 2,
    seed: int = 42,
):
    """ASSYST for water: sample, relax and perturb, combined into one training set.

    1. Random symmetric crystals of intact H2O molecules with 1 ... `max_ion`
       molecules per cell (at most `max_structures` in all).
    2. Each is relaxed with `engine` at constant volume and fully; structures
       whose molecules fell apart are dropped.
    3. The fully relaxed crystals are perturbed rigidly, so that the molecules
       stay intact: translations (`sigma`, Å) and rotations (`angle`, rad), and
       cell strains (`hydro`, `shear`). `samples` copies are drawn per structure
       and per kind of perturbation.

    `seed` seeds the sampling and both perturbations, so the same inputs always
    give the same structures.

    Returns the ASSYST stages ``spacegroups``, ``volume_relax``, ``full_relax``,
    ``rattle`` and ``stretch`` combined into one list.
    """
    from aiflow.core import Workflow

    from aiflow_nodes.atomistic.assyst2.molecules import (
        KeepIntactWater,
        RattleMolecules,
        StretchMolecules,
    )
    from aiflow_nodes.atomistic.assyst2.structures import (
        CombineStructureSets,
        ElementInput,
        SpaceGroupSampling,
    )
    from aiflow_nodes.atomistic.calculator.ase import (
        GenericOptimizerSettings,
        MapCalculatorOnStructures,
        Relax,
    )
    from aiflow_nodes.dataframe import GetColumnFromDataFrame

    inner = Workflow("AssystWaterCrystals")
    inner.Molecules = ElementInput(element="H2O", max_ion=max_ion)
    inner.Sampling = SpaceGroupSampling(
        elements=inner.Molecules,
        max_structures=max_structures,
        molecular=True,
        seed=seed,
        store=True,
    )

    inner.VolumeSettings = GenericOptimizerSettings()
    inner.FullSettings = GenericOptimizerSettings(max_steps=1000)
    inner.RelaxVolume = Relax(  # pylint: disable=no-value-for-parameter  # the map node supplies `structure`
        engine=engine, opt_parameters=inner.VolumeSettings, store=False
    )
    inner.RelaxFull = Relax(  # pylint: disable=no-value-for-parameter  # the map node supplies `structure`
        engine=engine,
        opt_parameters=inner.FullSettings,
        opt_mode="full",
        store=False,
    )

    inner.VolumeRelaxed = MapCalculatorOnStructures(
        structures=inner.Sampling,
        calculator=inner.RelaxVolume,
        store=True,
        store_structures=True,
    )
    inner.FullyRelaxed = MapCalculatorOnStructures(
        structures=inner.Sampling,
        calculator=inner.RelaxFull,
        store=True,
        store_structures=True,
    )

    inner.VolumeColumn = GetColumnFromDataFrame(
        df=inner.VolumeRelaxed, column_name="structure"
    )
    inner.FullColumn = GetColumnFromDataFrame(
        df=inner.FullyRelaxed, column_name="structure"
    )
    inner.VolumeIntact = KeepIntactWater(structures=inner.VolumeColumn)
    inner.FullIntact = KeepIntactWater(structures=inner.FullColumn)

    inner.Rattled = RattleMolecules(
        structures=inner.FullIntact,
        sigma=sigma,
        angle=angle,
        samples=samples,
        seed=seed,
    )
    inner.Stretched = StretchMolecules(
        structures=inner.FullIntact,
        hydro=hydro,
        shear=shear,
        samples=samples,
        seed=seed,
    )

    inner.TrainingSet = CombineStructureSets(  # pylint: disable=unexpected-keyword-arg  # PortList: the caller names the ports
        spacegroups=inner.Sampling,
        volume_relax=inner.VolumeIntact,
        full_relax=inner.FullIntact,
        rattle=inner.Rattled,
        stretch=inner.Stretched,
    )
    return inner.TrainingSet


@group_node("labelled")
def LabelStructures(
    structures,
    engine,
    max_energy_above_min: float | None = None,
    max_force: float | None = None,
):
    """Energies, forces and stresses of `structures` from `engine`, optionally filtered.

    Returns a DataFrame with the columns ``structure``, ``energy``, ``forces`` and
    ``stress``. With `max_energy_above_min` (eV/atom above the lowest) and
    `max_force` (largest atomic force, eV/Å) the extreme structures are dropped;
    both are off by default.
    """
    from aiflow.core import Workflow

    from aiflow_nodes.atomistic.assyst2.structures import FilterLabelledStructures
    from aiflow_nodes.atomistic.calculator.ase import (
        MapCalculatorOnStructures,
        Static,
    )

    inner = Workflow("LabelStructures")
    inner.Static = Static(engine=engine, store=False)  # pylint: disable=no-value-for-parameter  # the map node supplies `structure`
    inner.Labels = MapCalculatorOnStructures(
        structures=structures,
        calculator=inner.Static,
        store=True,
        t_forces=True,
        t_stress=True,
        store_structures=True,
    )
    inner.Filtered = FilterLabelledStructures(
        df=inner.Labels,
        max_energy_above_min=max_energy_above_min,
        max_force=max_force,
    )
    return inner.Filtered


@group_node("fig")
def EnergyHistogram(df, engine, bins: int = 50):
    """Histogram of the energy per H2O molecule of a labelled set.

    The dashed line marks the energy of one isolated, relaxed molecule from
    `engine`, which should be the engine that labelled `df`.
    """
    from aiflow.core import Workflow

    from aiflow_nodes.atomistic.assyst2.molecules import (
        EnergyPerMolecule,
        IsolatedMoleculeEnergy,
    )
    from aiflow_nodes.plotting import Histogram, InputPlotOptions

    inner = Workflow("EnergyHistogram")
    inner.Energies = EnergyPerMolecule(df=df)
    inner.Isolated = IsolatedMoleculeEnergy(engine=engine, molecule="H2O")
    inner.Options = InputPlotOptions(legend_label="energy per H2O")
    inner.Plot = Histogram(
        x=inner.Energies,
        bins=bins,
        options=inner.Options,
        vline=inner.Isolated,
        vline_label="isolated H2O molecule",
    )
    return inner.Plot


@group_node("fig")
def PairCorrelationPlots(
    df,
    r_max: float = 6.0,
    bins: int = 120,
    exclude_intramolecular: bool = True,
):
    """O-O, O-H and H-H pair correlation functions of a labelled set, in one plot.

    `df` needs a ``structure`` column. With `exclude_intramolecular` the pairs
    inside one molecule are left out so that the sharp bond peaks do not hide
    the intermolecular structure.
    """
    from aiflow.core import PortList, Workflow

    from aiflow_nodes.atomistic.structure.rdf import PairCorrelation
    from aiflow_nodes.dataframe import GetColumnFromDataFrame
    from aiflow_nodes.plotting import InputPlotOptions, MergePlots, Plot

    inner = Workflow("PairCorrelationPlots")
    inner.Structures = GetColumnFromDataFrame(df=df, column_name="structure")

    curves = []
    for a, b in (("O", "O"), ("O", "H"), ("H", "H")):
        pair = f"{a}{b}"
        gofr = PairCorrelation(
            structures=inner.Structures,
            element_a=a,
            element_b=b,
            r_max=r_max,
            bins=bins,
            exclude_intramolecular=exclude_intramolecular,
        )
        setattr(inner, f"PairCorrelation{pair}", gofr)
        options = InputPlotOptions(
            legend_label=f"{a}-{b}", x_label="r (Å)", y_label="g(r)"
        )
        setattr(inner, f"Options{pair}", options)
        curve = Plot(y=gofr.outputs.g, x=gofr.outputs.r, options=options)
        setattr(inner, f"Plot{pair}", curve)
        curves.append(curve)

    inner.Merged = MergePlots(
        figures=PortList(["fig1", "fig2", "fig3"]),
        fig1=curves[0],
        fig2=curves[1],
        fig3=curves[2],
    )
    return inner.Merged


@group_node("fig")
def PairCorrelationMap(
    df,
    r_max: float = 6.0,
    bins: int = 60,
    slab: float = 1.0,
):
    """2D pair correlation of a labelled set, in the frame of each water molecule.

    `df` needs a ``structure`` column. The oxygen of the central molecule is in
    the origin and its mean O-H vector points along y; hydrogens of the
    neighbours are plotted positive, oxygens negative. Only atoms within `slab`
    Å of the molecular plane are shown.
    """
    from aiflow.core import Workflow

    from aiflow_nodes.atomistic.structure.rdf import (
        PairCorrelation2D,
        PlotPairCorrelation2D,
    )
    from aiflow_nodes.dataframe import GetColumnFromDataFrame

    inner = Workflow("PairCorrelationMap")
    inner.Structures = GetColumnFromDataFrame(df=df, column_name="structure")
    inner.Map = PairCorrelation2D(
        structures=inner.Structures, r_max=r_max, bins=bins, slab=slab
    )
    inner.Plot = PlotPairCorrelation2D(
        x=inner.Map.outputs.x,
        y=inner.Map.outputs.y,
        g_hydrogen=inner.Map.outputs.g_hydrogen,
        g_oxygen=inner.Map.outputs.g_oxygen,
    )
    return inner.Plot


@group_node("plot")
def ViewStructure(structures, index: int = 0, particle_size: float = 2.0):
    """3D view of one structure of a list; change `index` to inspect others."""
    from aiflow.core import Workflow
    from aiflow.core.stdlib import GetItem

    from aiflow_nodes.atomistic.structure.view import Plot3d

    inner = Workflow("ViewStructure")
    inner.Structure = GetItem(obj=structures, index=index)
    inner.View = Plot3d(structure=inner.Structure, particle_size=particle_size)
    return inner.View
