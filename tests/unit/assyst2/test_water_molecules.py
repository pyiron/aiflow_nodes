"""Intact-water ASSYST pipeline: molecular sampling and rigid perturbations."""

import numpy as np
import pytest

from aiflow_nodes.atomistic.assyst2.molecules import (
    RattleMolecules,
    StretchMolecules,
    _water_molecules,
)
from aiflow_nodes.atomistic.assyst2.structures import (
    ElementInput,
    SpaceGroupSampling,
)
from aiflow_nodes.atomistic.structure._atoms import _resolve_atoms


@pytest.fixture(scope="module")
def crystals():
    elements = ElementInput(element="H2O", min_ion=2, max_ion=2).run()
    return SpaceGroupSampling(
        elements=elements, spacegroups=[1, 2, 14, 19], max_structures=4, molecular=True
    ).run()


def _internal_geometry(atoms, molecules):
    """O-H distances and the H-H distance of every molecule, sorted.

    The molecules are given, not detected: after a strong perturbation a
    neighbour's H can come closer than the bond cutoff.
    """
    out = []
    for o, h1, h2 in molecules:
        out.append(
            sorted(
                [
                    atoms.get_distance(o, h1, mic=True),
                    atoms.get_distance(o, h2, mic=True),
                    atoms.get_distance(h1, h2, mic=True),
                ]
            )
        )
    return np.array(sorted(out, key=lambda x: x[0]))


def test_molecular_sampling_gives_intact_water(crystals):
    assert len(crystals) > 0
    for crystal in crystals:
        atoms = _resolve_atoms(crystal)
        assert len(atoms) == 6
        assert len(_water_molecules(atoms)) == 2


def test_atoms_that_are_not_water_are_rejected():
    from ase.build import bulk

    with pytest.raises(ValueError, match="H2O"):
        _water_molecules(bulk("Cu"))


@pytest.mark.parametrize(
    "node",
    [
        lambda s: RattleMolecules(structures=s, sigma=0.3, angle=0.3, samples=2),
        lambda s: StretchMolecules(structures=s, hydro=0.1, shear=0.05, samples=2),
    ],
    ids=["rattle", "stretch"],
)
def test_perturbations_keep_molecules_rigid(crystals, node):
    perturbed = node(crystals).run()
    assert len(perturbed) == 2 * len(crystals)
    for original, new in zip(
        [c for c in crystals for _ in range(2)], perturbed, strict=True
    ):
        original, new = _resolve_atoms(original), _resolve_atoms(new)
        molecules = _water_molecules(original)
        np.testing.assert_allclose(
            _internal_geometry(new, molecules),
            _internal_geometry(original, molecules),
            atol=1e-8,
        )
        assert not np.allclose(new.positions, original.positions)


def test_close_contact_is_not_a_bond():
    from ase import Atoms

    # second molecule's H is 1.14 Å from the first O, but its own O is at 0.97 Å
    water = Atoms(
        "OHHOHH",
        positions=[
            (0, 0, 0), (0.96, 0, 0), (-0.24, 0.93, 0),
            (3.0, 0, 0), (2.03, 0, 0), (3.24, 0.93, 0),
        ],
        cell=[20, 20, 20],
        pbc=True,
    )  # fmt: skip
    assert len(_water_molecules(water)) == 2


def test_keep_intact_water_drops_proton_transfer(crystals):
    from aiflow_nodes.atomistic.assyst2.molecules import KeepIntactWater

    broken = _resolve_atoms(crystals[0]).copy()
    (o, *_), (_, h, _) = _water_molecules(broken)
    # put an H of the other molecule next to this O, away from its own O
    broken.positions[h] = broken.positions[o] + (0.5, 0.5, 0.5)
    kept = KeepIntactWater(structures=[crystals[0], broken]).run()
    assert len(kept) == 1


def test_labelled_structures_are_readable_by_the_ace_fit(crystals, tmp_path):
    import pandas as pd

    from aiflow_nodes.atomistic.assyst2.structures import SaveLabelledStructures
    from aiflow_nodes.atomistic.ml_potentials.fitting.linearfit import (
        ReadPickledDatasetAsDataframe,
    )

    n = len(crystals)
    labels = pd.DataFrame(
        {
            "structure": crystals,
            "energy": np.linspace(-15.0, -14.0, n),
            "forces": [np.zeros((len(_resolve_atoms(c)), 3)) for c in crystals],
        }
    )
    path = SaveLabelledStructures(df=labels, filename=str(tmp_path / "set")).run()
    assert path.endswith(".pckl.gz")

    df = ReadPickledDatasetAsDataframe(file_path=path, compression="gzip").run()
    assert len(df) == n
    assert {"ase_atoms", "NUMBER_OF_ATOMS", "energy_corrected", "forces", "pbc"} <= set(
        df.columns
    )
    assert (df["NUMBER_OF_ATOMS"] == 6).all()
    np.testing.assert_allclose(df["energy_corrected"], labels["energy"])


def test_labelled_structures_need_forces(crystals, tmp_path):
    import pandas as pd

    from aiflow_nodes.atomistic.assyst2.structures import SaveLabelledStructures

    with pytest.raises(ValueError, match="forces"):
        SaveLabelledStructures._original_func(
            df=pd.DataFrame({"structure": crystals, "energy": [0.0] * len(crystals)}),
            filename=str(tmp_path / "set"),
        )


def _labelled(crystals, energies, force_scale):
    import pandas as pd

    return pd.DataFrame(
        {
            "structure": crystals,
            "energy": energies,
            "forces": [
                np.full((len(_resolve_atoms(c)), 3), s)
                for c, s in zip(crystals, force_scale, strict=True)
            ],
        }
    )


def test_filter_drops_high_energy_and_high_force(crystals):
    from aiflow_nodes.atomistic.assyst2.structures import FilterLabelledStructures

    n = 5
    crystals = [crystals[0]] * n  # 6 atoms each
    # energies per atom: 0, 0.1, 1.0 and (n - 3) x 0 eV above the minimum
    energies = np.array([0.0, 0.6, 6.0] + [0.0] * (n - 3))
    forces = [0.1] * n
    forces[-1] = 5.0  # |f| = 5 * sqrt(3) per atom
    df = _labelled(crystals, energies, forces)

    both = FilterLabelledStructures(
        df=df, max_energy_above_min=0.5, max_force=1.0
    ).run()
    expected = [i for i in range(n) if i not in (2, n - 1)]
    assert list(both["energy"]) == [energies[i] for i in expected]
    assert list(both.index) == list(range(len(expected)))

    assert len(FilterLabelledStructures(df=df).run()) == n  # no limits, no change
    assert len(FilterLabelledStructures(df=df, max_force=1.0).run()) == n - 1


def test_filter_needs_forces(crystals):
    import pandas as pd

    from aiflow_nodes.atomistic.assyst2.structures import FilterLabelledStructures

    with pytest.raises(ValueError, match="forces"):
        FilterLabelledStructures._original_func(
            df=pd.DataFrame({"structure": crystals, "energy": [0.0] * len(crystals)})
        )


def test_histogram_marks_a_reference_line():
    from aiflow_nodes.plotting import Histogram

    fig = Histogram(x=[1.0, 2.0, 3.0], vline=2.5, vline_label="reference").run()
    ax = fig.axes[0]
    assert [line.get_xdata()[0] for line in ax.lines] == [2.5]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["reference"]


def test_mlip_engine_switches_to_an_ace_file(tmp_path):
    from ase.build import molecule
    from pyace import create_multispecies_basis_config

    from aiflow_nodes.atomistic.engine.mlip import MLIPEngine
    from aiflow_nodes.atomistic.ml_potentials.fitting.linearfit import (
        ParameterizePotentialConfig,
    )

    config = ParameterizePotentialConfig._original_func(
        nrad_max=(4, 2, 1, 1),
        l_max=(0, 2, 1, 1),
        number_of_functions_per_element=5,
        rcut=4.0,
    )
    config.elements = ["H", "O"]
    path = tmp_path / "tiny.yaml"
    create_multispecies_basis_config(config.to_dict()).save(str(path))

    engine = MLIPEngine(model="ACE", ace_potential_file=str(path)).run()
    atoms = molecule("H2O")
    atoms.calc = engine.calculator
    assert np.isfinite(atoms.get_potential_energy())


def test_mlip_engine_ace_needs_a_file():
    from aiflow_nodes.atomistic.engine.mlip import MLIPEngine

    with pytest.raises(ValueError, match="ace_potential_file"):
        MLIPEngine._original_func(model="ACE")


def test_mlip_engine_names_the_missing_ace_file(tmp_path):
    from aiflow_nodes.atomistic.engine.mlip import MLIPEngine

    missing = tmp_path / "nothing.yace"
    with pytest.raises(FileNotFoundError, match="nothing.yace"):
        MLIPEngine._original_func(model="ACE", ace_potential_file=str(missing))


def _fingerprint(structures):
    """Cells and positions of all structures, for comparing two runs."""
    out = []
    for structure in structures:
        atoms = _resolve_atoms(structure)
        out.append(np.concatenate([atoms.cell.array.ravel(), atoms.positions.ravel()]))
    return out


def _same(first, second):
    return len(first) == len(second) and all(
        np.allclose(a, b) for a, b in zip(first, second, strict=True)
    )


def _perturb(node, crystals, **kwargs):
    return node(structures=crystals, samples=3, **kwargs).run()


@pytest.mark.parametrize(
    "node, kwargs",
    [
        (RattleMolecules, {"sigma": 0.2, "angle": 0.2}),
        (StretchMolecules, {"hydro": 0.1, "shear": 0.05}),
    ],
    ids=["RattleMolecules", "StretchMolecules"],
)
def test_molecule_perturbations_are_reproducible(crystals, node, kwargs):
    first = _fingerprint(_perturb(node, crystals, seed=7, **kwargs))
    again = _fingerprint(_perturb(node, crystals, seed=7, **kwargs))
    other = _fingerprint(_perturb(node, crystals, seed=8, **kwargs))
    assert _same(first, again)
    assert not _same(first, other)
    # the samples of one run are different draws
    assert not np.allclose(first[0], first[1])


@pytest.mark.parametrize("element, molecular", [("H2O", True), ("Cu", False)])
def test_sampling_is_reproducible(element, molecular):
    elements = ElementInput(element=element, min_ion=2, max_ion=2).run()

    def sample(seed):
        return _fingerprint(
            SpaceGroupSampling(
                elements=elements,
                spacegroups=[1, 2, 4],
                max_structures=3,
                molecular=molecular,
                seed=seed,
            ).run()
        )

    first = sample(3)
    assert len(first) > 0
    assert _same(first, sample(3))
    assert not _same(first, sample(4))
