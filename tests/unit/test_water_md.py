"""Snapshots of an MD trajectory: after equilibration and far enough apart."""

from types import SimpleNamespace

import numpy as np
import pytest

from aiflow_nodes.atomistic.water_md import MDSnapshots, TIP3PWaterMD

N_FRAMES = 11
TIME_STEP = 0.5  # fs
STEPS_BETWEEN_FRAMES = 500  # so one frame every 0.25 ps


@pytest.fixture
def md():
    """A trajectory of one water molecule whose x coordinates number the frames."""
    steps = STEPS_BETWEEN_FRAMES * np.arange(N_FRAMES)
    positions = np.zeros((N_FRAMES, 3, 3))
    positions[:, :, 0] = np.arange(N_FRAMES)[:, None]
    cells = np.array([np.eye(3) * (10.0 + k) for k in range(N_FRAMES)])
    return SimpleNamespace(
        steps=steps, positions=positions, cells=cells, species=["O", "H", "H"]
    )


def _frames(snapshots):
    """The frame numbers of the snapshots, from the x coordinate of their atoms."""
    return [int(round(s.positions[0, 0])) for s in snapshots["structure"]]


def test_leaves_out_the_equilibration_and_keeps_the_spacing(md):
    snapshots = MDSnapshots(
        md=md, time_step=TIME_STEP, equilibration=1.0, spacing=0.6
    ).run()
    # frames are 0.25 ps apart: 1.0 ps is frame 4; 0.6 ps later is the next
    # frame at or after 1.6 ps (frame 7), then frame 10
    assert _frames(snapshots) == [4, 7, 10]
    np.testing.assert_allclose(snapshots["time_ps"], [1.0, 1.75, 2.5])
    np.testing.assert_array_equal(snapshots["step"], [2000, 3500, 5000])


def test_snapshots_are_further_apart_than_the_spacing(md):
    snapshots = MDSnapshots(md=md, time_step=TIME_STEP, spacing=0.8).run()
    assert np.diff(snapshots["time_ps"]).min() >= 0.8


def test_a_small_spacing_gives_every_frame_after_the_equilibration(md):
    snapshots = MDSnapshots(
        md=md, time_step=TIME_STEP, equilibration=1.0, spacing=0.0
    ).run()
    assert _frames(snapshots) == list(range(4, N_FRAMES))


def test_a_snapshot_is_a_periodic_structure_with_the_cell_of_its_frame(md):
    snapshots = MDSnapshots(
        md=md, time_step=TIME_STEP, equilibration=1.0, spacing=0.6
    ).run()
    for frame, atoms in zip(_frames(snapshots), snapshots["structure"], strict=True):
        assert atoms.get_chemical_symbols() == ["O", "H", "H"]
        assert atoms.pbc.all()
        np.testing.assert_allclose(atoms.cell.array, np.eye(3) * (10.0 + frame))


def test_equilibration_after_the_end_of_the_trajectory_is_an_error(md):
    with pytest.raises(ValueError, match="trajectory ends at 2.5 ps"):
        MDSnapshots(md=md, time_step=TIME_STEP, equilibration=3.0).run()


def test_the_md_group_hands_over_the_trajectory():
    assert set(TIP3PWaterMD().outputs.keys()) == {"md"}


def _pair_coeff_oo(potential):
    (line,) = [c for c in potential.iloc[0]["Config"] if c.startswith("pair_coeff 2 2")]
    return line.split()[3:5]


def test_water_potential_keeps_its_oxygen_parameters_by_default():
    from aiflow_nodes.electrochemistry.structure.equilibrate import WaterPotential

    potential, _ = WaterPotential._original_func()
    assert _pair_coeff_oo(potential) == ["0.102", "3.188"]


def test_water_potential_takes_the_oxygen_parameters_of_tip3p():
    from aiflow_nodes.electrochemistry.structure.equilibrate import WaterPotential

    potential, _ = WaterPotential._original_func(epsilon_oo=0.1521, sigma_oo=3.1507)
    assert _pair_coeff_oo(potential) == ["0.1521", "3.1507"]
