"""Real LAMMPS: a short TIP3P water run, its snapshots and their pair correlation."""

import numpy as np
import pytest

from aiflow_nodes.atomistic.assyst2.molecules import _water_molecules
from aiflow_nodes.atomistic.structure._atoms import _resolve_atoms
from aiflow_nodes.atomistic.structure.rdf import PairCorrelation, PairCorrelation2D
from aiflow_nodes.atomistic.water_md import MDSnapshots, TIP3PWaterMD


@pytest.fixture(scope="module")
def run_directory(tmp_path_factory):
    return tmp_path_factory.mktemp("tip3p")


@pytest.fixture(scope="module")
def snapshots(run_directory):
    # 64 molecules, 0.5 ps: only checks that the chain works, not the physics
    md = TIP3PWaterMD(
        n_molecules=64,
        n_steps=1000,
        n_print=250,
        time_step=0.5,
        working_directory=str(run_directory),
    ).run()
    return MDSnapshots(md=md, time_step=0.5, equilibration=0.1, spacing=0.1).run()


def test_snapshots_are_water_at_about_the_density_of_water(snapshots):
    # frames every 0.125 ps; all from 0.125 ps on are 0.1 ps or more apart
    assert list(snapshots["time_ps"]) == [0.125, 0.25, 0.375, 0.5]
    for structure in snapshots["structure"]:
        atoms = _resolve_atoms(structure)
        assert len(_water_molecules(atoms)) == 64
        mass_in_g = atoms.get_masses().sum() / 6.02214076e23
        density = mass_in_g / (atoms.get_volume() * 1e-24)
        assert 0.8 < density < 1.2


def test_pair_correlations_of_the_snapshots(snapshots):
    structures = list(snapshots["structure"])
    r, g = PairCorrelation(
        structures=structures,
        element_a="O",
        element_b="O",
        r_max=6.0,
        bins=60,
        exclude_intramolecular=True,
    ).run()
    assert np.isfinite(g).all()
    assert g[r < 2.2].max() < 0.2  # no oxygen is closer than the hydrogen bond
    x, y, g_h, g_o = PairCorrelation2D(structures=structures, bins=30).run()
    assert g_h.shape == g_o.shape == (30, 30)
    assert g_o.sum() > 0


def test_the_run_uses_the_lennard_jones_parameters_of_tip3p(snapshots, run_directory):
    potential = (run_directory / "potential.inp").read_text()
    assert "pair_coeff 2 2 0.1521 3.1507" in potential
