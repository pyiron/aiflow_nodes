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
    o = list(broken.symbols).index("O")
    h = [i for i, s in enumerate(broken.symbols) if s == "H"][-1]
    # put an H of another molecule next to this O, away from its own O
    broken.positions[h] = broken.positions[o] + (0.5, 0.5, 0.5)
    kept = KeepIntactWater(structures=[crystals[0], broken]).run()
    assert len(kept) == 1
