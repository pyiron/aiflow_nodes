"""MDEquilibrationNodes: drift helpers, the drift condition, series extraction
and segment paths (no LAMMPS run)."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from aiflow_nodes.MDEquilibrationNodes import (
    RESTART_FILENAME,
    MDSegmentSeries,
    ProceedWhileDrifting,
    SegmentPaths,
    relative_drift,
    windowed_drift,
)


# --- relative_drift -----------------------------------------------------------
def test_relative_drift_of_a_ramp_is_its_fractional_change():
    steps = np.arange(0, 1100, 100)
    values = 100.0 + 0.01 * steps  # 100 -> 110, mean 105
    assert relative_drift(values, steps) == pytest.approx(10.0 / 105.0)


def test_relative_drift_does_not_depend_on_the_step_unit():
    values = np.linspace(1.0, 2.0, 11)
    a = relative_drift(values, np.arange(11))
    b = relative_drift(values, np.arange(11) * 1000)
    assert a == pytest.approx(b)


def test_relative_drift_of_a_constant_is_zero():
    assert relative_drift(np.full(20, 300.0)) == pytest.approx(0.0)


def test_relative_drift_floor_caps_the_scale_near_zero():
    values = np.linspace(-0.01, 0.01, 11)  # mean 0, change 0.02
    assert relative_drift(values, floor=0.1) == pytest.approx(0.02 / 0.1)


def test_relative_drift_mean_zero_without_floor_raises():
    with pytest.raises(ValueError, match="give a floor"):
        relative_drift(np.linspace(-1.0, 1.0, 11))


def test_relative_drift_too_short_is_zero_and_length_mismatch_raises():
    assert relative_drift([5.0]) == 0.0
    with pytest.raises(ValueError, match="differ in length"):
        relative_drift([1.0, 2.0, 3.0], [0, 1])


# --- windowed_drift -----------------------------------------------------------
def _steep_start_then_flat(n=60, n_steep=10, start=600.0, end=300.0):
    """Relaxing from `start` to `end` in the first frames, then constant."""
    y = np.full(n, end)
    y[:n_steep] = np.linspace(start, end, n_steep)
    return y


def test_windowed_drift_isolates_the_steep_start():
    y = _steep_start_then_flat()
    d = windowed_drift(y, window=10)
    assert len(d) == 6
    assert abs(d[0]) > 0.5  # the steep first window
    assert all(abs(x) < 1e-12 for x in d[1:])
    assert abs(relative_drift(y)) > 0.1  # the whole-segment fit is fooled


def test_windowed_drift_last_window_ends_at_the_last_frame():
    y = np.concatenate([np.zeros(3) + 1.0, np.linspace(1.0, 2.0, 20)])  # 23 frames
    d = windowed_drift(y, window=10)
    assert len(d) == 2  # 3 leading frames dropped
    assert d[-1] == pytest.approx(relative_drift(y[-10:]))


def test_windowed_drift_short_series_is_one_window():
    y = np.linspace(1.0, 2.0, 5)
    assert windowed_drift(y, window=10) == [pytest.approx(relative_drift(y))]


def test_windowed_drift_rejects_tiny_windows():
    with pytest.raises(ValueError, match="window"):
        windowed_drift(np.arange(10.0), window=1)


# --- ProceedWhileDrifting -----------------------------------------------------
def _series(n=60, temperature=None, drift_box=0.0):
    steps = np.arange(n) * 100
    rng = np.random.default_rng(0)
    t = 300.0 + rng.normal(0, 0.1, n) if temperature is None else temperature
    e = -3.36 * 108 + rng.normal(0, 1e-4, n)
    box = np.tile([12.15, 12.15, 12.15], (n, 1)) * (
        1 + drift_box * np.arange(n)[:, None]
    )
    p = rng.normal(0, 1e-4, (n, 3))  # GPa, around 0
    return {
        "temperatures": t,
        "energies": e,
        "box_lengths": box,
        "pressures": p,
        "steps": steps,
    }


def test_condition_stops_on_settled_data():
    proceed, drifts = ProceedWhileDrifting._original_func(**_series(), threshold=0.01)
    assert proceed is False
    assert set(drifts) == {
        "temperature",
        "energy",
        "box_a",
        "box_b",
        "box_c",
        "Pxx",
        "Pyy",
        "Pzz",
    }


def test_condition_ignores_a_steep_start():
    data = _series(temperature=_steep_start_then_flat())
    proceed, drifts = ProceedWhileDrifting._original_func(**data, threshold=0.01)
    assert proceed is False
    assert abs(drifts["temperature"][0]) > 0.01  # first window steep, not counted


def test_condition_proceeds_while_one_series_drifts():
    data = _series(drift_box=1e-3)  # box grows ~0.1% per frame
    proceed, _ = ProceedWhileDrifting._original_func(**data, threshold=0.001)
    assert proceed is True


def test_condition_needs_enough_windows():
    data = _series(n=15)  # one 10-frame window
    proceed, _ = ProceedWhileDrifting._original_func(
        **data, threshold=0.01, window=10, windows_required=2
    )
    assert proceed is True


def test_condition_missing_series_raises():
    data = _series()
    data["pressures"] = None
    with pytest.raises(ValueError, match="no data"):
        ProceedWhileDrifting._original_func(**data)


# --- MDSegmentSeries ----------------------------------------------------------
def test_series_extracts_diagonals_and_box_lengths():
    from ase.build import bulk

    n = 4
    cells = np.tile(np.diag([4.05, 4.10, 4.20]), (n, 1, 1))
    p = np.zeros((n, 3, 3))
    p[:, 0, 0], p[:, 1, 1], p[:, 2, 2] = 0.1, 0.2, 0.3
    p[:, 0, 1] = 9.0  # off-diagonal, not used
    atoms = bulk("Al", cubic=True)
    pos = np.tile(atoms.get_positions(), (n, 1, 1)) + 0.01
    md = SimpleNamespace(
        temperatures=np.full(n, 300.0),
        energies_pot=np.full(n, -13.4),
        cells=cells,
        pressures=p,
        steps=np.arange(n) * 100,
        positions=pos,
    )
    t, e, box, pr, steps, structure = MDSegmentSeries._original_func(
        md_output=md, structure=atoms
    )
    np.testing.assert_allclose(box[-1], [4.05, 4.10, 4.20])
    np.testing.assert_allclose(pr[-1], [0.1, 0.2, 0.3])
    assert steps.tolist() == [0, 100, 200, 300]
    np.testing.assert_allclose(structure.cell.lengths(), [4.05, 4.10, 4.20])
    np.testing.assert_allclose(structure.get_positions(), pos[-1])
    assert atoms.cell.lengths()[0] == pytest.approx(4.05)  # input untouched


def test_series_frame_count_mismatch_raises():
    md = SimpleNamespace(
        temperatures=np.zeros(3),
        energies_pot=np.zeros(2),
        cells=np.tile(np.eye(3), (3, 1, 1)),
        pressures=np.zeros((3, 3, 3)),
        steps=np.arange(3),
        positions=None,
    )
    with pytest.raises(ValueError, match="frames"):
        MDSegmentSeries._original_func(md_output=md)


# --- SegmentPaths -------------------------------------------------------------
def test_segment_paths():
    wd, restart, nxt = SegmentPaths._original_func(run_root="/runs/eq", segment=3)
    assert wd == os.path.join("/runs/eq", "segment_0003")
    assert restart == os.path.join(wd, RESTART_FILENAME)
    assert nxt == 4


# --- ConcatSegmentSeries ------------------------------------------------------
def _history(n_segments=3, n=11, steps_per=1000):
    import pandas as pd

    rows = []
    for i in range(n_segments):
        steps = np.linspace(0, steps_per, n)
        base = 100.0 * i
        rows.append(
            {
                "iteration": i + 1,
                "temperatures": base + steps / steps_per,  # 0..1 within segment
                "energies": -base - steps / steps_per,
                "box_lengths": np.tile([1.0, 2.0, 3.0], (n, 1)) + i,
                "pressures": np.tile([0.1, 0.2, 0.3], (n, 1)) * (i + 1),
                "steps": steps,
            }
        )
    return pd.DataFrame(rows)


def test_concat_offsets_steps_and_drops_the_repeated_restart_frame():
    from aiflow_nodes.MDEquilibrationNodes import ConcatSegmentSeries

    out = ConcatSegmentSeries._original_func(history=_history(), time_step=1.0)
    time, t, e, pxx, pyy, pzz, lx, ly, lz, starts = out
    assert len(time) == 11 + 10 + 10
    assert np.all(np.diff(time) > 0)  # continuous, no repeated time
    assert time[-1] == pytest.approx(3.0)  # 3 x 1000 steps x 1 fs = 3 ps
    np.testing.assert_allclose(starts, [0.0, 1.0, 2.0])
    assert t[11] == pytest.approx(100.1)  # segment 2 starts after its frame 0
    np.testing.assert_allclose([pxx[-1], pyy[-1], pzz[-1]], [0.3, 0.6, 0.9])
    np.testing.assert_allclose([lx[0], ly[0], lz[0]], [1.0, 2.0, 3.0])
    assert len(e) == len(lx) == len(pzz) == len(time)


def test_concat_sorts_by_iteration_and_needs_the_recorded_series():
    from aiflow_nodes.MDEquilibrationNodes import ConcatSegmentSeries

    h = _history().iloc[::-1]
    time = ConcatSegmentSeries._original_func(history=h)[0]
    assert np.all(np.diff(time) > 0)
    with pytest.raises(ValueError, match="record"):
        ConcatSegmentSeries._original_func(history=h.drop(columns=["pressures"]))
