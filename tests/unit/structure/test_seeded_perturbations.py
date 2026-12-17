"""The random perturbation nodes give the same structures for the same seed."""

import numpy as np
import pytest
from ase.build import bulk

from aiflow_nodes.atomistic.structure._atoms import _resolve_atoms
from aiflow_nodes.atomistic.structure.transform import (
    RattleAndStrech,
    RattleLoop,
    Stretch,
    StretchLoop,
)


@pytest.fixture
def cells():
    return [bulk("Al", cubic=True), bulk("Cu", cubic=True)]


def _fingerprint(structures):
    out = []
    for structure in structures:
        atoms = _resolve_atoms(structure)
        out.append(np.concatenate([atoms.cell.array.ravel(), atoms.positions.ravel()]))
    return out


def _same(first, second):
    return len(first) == len(second) and all(
        np.allclose(a, b) for a, b in zip(first, second, strict=True)
    )


def _run(name, cells, seed):
    if name == "RattleAndStrech":
        return RattleAndStrech(cells[0], 0.1, 3, seed=seed).run()
    if name == "RattleLoop":
        return RattleLoop(cells, 0.1, 3, seed=seed).run()
    if name == "Stretch":
        return Stretch(cells[0], 0.05, 0.02, 3, seed=seed).run()
    return StretchLoop(cells, 0.05, 0.02, 3, seed=seed).run()


@pytest.mark.parametrize(
    "name", ["RattleAndStrech", "RattleLoop", "Stretch", "StretchLoop"]
)
def test_same_seed_same_structures(cells, name):
    first = _fingerprint(_run(name, cells, 1))
    assert len(first) >= 3
    assert _same(first, _fingerprint(_run(name, cells, 1)))
    assert not _same(first, _fingerprint(_run(name, cells, 2)))
    assert not np.allclose(first[0], first[1])  # the samples differ from each other


def test_rattle_noise_differs_between_samples(cells):
    """Every sample once got the same rattle (ASE's default seed, 42)."""
    out = [_resolve_atoms(s) for s in RattleAndStrech(cells[0], 0.1, 3).run()]
    noise = [a.get_scaled_positions() - cells[0].get_scaled_positions() for a in out]
    assert not np.allclose(noise[0], noise[1], atol=1e-3)
