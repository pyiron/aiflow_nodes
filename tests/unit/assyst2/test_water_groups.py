"""Group nodes of the water ASSYST workflow: ports and pairing with the inner nodes."""

import numpy as np
import pandas as pd
import pytest
from ase.build import molecule

from aiflow_nodes.atomistic.assyst2 import water
from aiflow_nodes.atomistic.engine.ase import EMT
from aiflow_nodes.atomistic.structure._atoms import _ase_to_data, _resolve_atoms


def _structures(n=3):
    out = []
    for k in range(n):
        atoms = molecule("H2O")
        atoms.set_cell([8.0, 8.0, 8.0])
        atoms.center()
        atoms.pbc = True
        atoms.rattle(0.02, seed=k)
        out.append(atoms)
    return out


def test_group_nodes_expose_the_documented_ports():
    ports = {
        water.AssystWaterCrystals: {"training_set"},
        water.LabelStructures: {"labelled"},
        water.EnergyHistogram: {"fig"},
        water.PairCorrelationPlots: {"fig"},
        water.PairCorrelationMap: {"fig"},
        water.ViewStructure: {"plot"},
    }
    for group, names in ports.items():
        assert set(group().outputs.keys()) == names, group.__name__


def test_assyst_group_samples_relaxes_and_perturbs_with_the_given_engine():
    engine = EMT().run()
    training_set = water.AssystWaterCrystals(
        engine=engine, max_ion=1, max_structures=3, samples=2
    ).run()
    # sampled + volume-relaxed + fully relaxed + 2 rattles + 2 strains per survivor
    assert len(training_set) >= 3
    for structure in training_set:
        assert sorted(_resolve_atoms(structure).get_chemical_symbols()) == [
            "H",
            "H",
            "O",
        ]


def test_assyst_group_gives_the_same_training_set_for_the_same_seed():
    engine = EMT().run()

    def training_set(seed):
        structures = water.AssystWaterCrystals(
            engine=engine, max_ion=2, max_structures=4, samples=2, seed=seed
        ).run()
        return [
            np.concatenate([a.cell.array.ravel(), a.positions.ravel()])
            for a in map(_resolve_atoms, structures)
        ]

    first = training_set(5)
    again = training_set(5)
    other = training_set(6)
    assert len(first) > 4
    assert len(first) == len(again)
    assert all(np.allclose(a, b) for a, b in zip(first, again, strict=True))
    assert len(first) != len(other) or not all(
        np.allclose(a, b) for a, b in zip(first, other, strict=True)
    )


def test_pair_correlation_plot_has_three_labelled_curves():
    df = pd.DataFrame({"structure": _structures(3)})
    fig = water.PairCorrelationPlots(df=df, r_max=4.0, bins=40).run()
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["O-O", "O-H", "H-H"]
    assert ax.get_xlabel() == "r (Å)"
    assert len(ax.lines) == 3


def test_pair_correlation_map_is_a_labelled_hydrogen_minus_oxygen_image():
    df = pd.DataFrame({"structure": _structures(3)})
    fig = water.PairCorrelationMap(df=df, r_max=4.0, bins=20).run()
    ax = fig.axes[0]
    assert ax.images[0].get_array().shape == (20, 20)
    assert "x" in ax.get_xlabel()
    assert "y" in ax.get_ylabel()


def test_labelling_and_filtering_a_set_with_an_engine():
    engine = EMT().run()
    structures = [_ase_to_data(s) for s in _structures(3)]
    labelled = water.LabelStructures(structures=structures, engine=engine).run()
    assert [len(_resolve_atoms(s)) for s in labelled["structure"]] == [3, 3, 3]
    assert np.isfinite(labelled["energy"]).all()
    assert {"forces", "stress"} <= set(labelled.columns)

    none_left = water.LabelStructures(
        structures=structures, engine=engine, max_force=-1.0
    ).run()
    assert len(none_left) == 0


def test_energy_histogram_marks_the_isolated_molecule():
    engine = EMT().run()
    structures = [_ase_to_data(s) for s in _structures(3)]
    labelled = water.LabelStructures(structures=structures, engine=engine).run()
    fig = water.EnergyHistogram(df=labelled, engine=engine, bins=5).run()
    assert len(fig.axes[0].lines) == 1  # the isolated-molecule line
    assert "isolated H2O molecule" in [
        t.get_text() for t in fig.axes[0].get_legend().get_texts()
    ]


@pytest.mark.parametrize("index", [0, 2])
def test_view_structure_picks_the_requested_structure(index):
    pytest.importorskip("nglview")
    widget = water.ViewStructure(structures=_structures(3), index=index).run()
    assert widget is not None
