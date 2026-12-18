"""MD equilibration at a given temperature (staging module).

One equilibration *segment* is an ordinary (non-modular) LAMMPS MD run,
built from the existing chain

    CreateLammpsStructure -> CreateLammpsMDInput -> RunLammpsBase -> ParseLammpsOutput

Every segment writes a restart file; the next segment starts from it
(`read_restart`, positions, velocities and box carried over, no new velocity
draw). `WhileLoop` (`aiflow_nodes.controls_loops`) repeats segments until the
drift of every monitored series is below a threshold:

    body      = MDEquilibrationSegment(...)
    condition = ProceedWhileDrifting(threshold=0.01)
    WhileLoop(body, condition,
              carry="restart_file -> read_restart_filename, segment_next -> segment")

Monitored per segment (all from the parsed MD output): temperature, potential
energy, the three box lengths a, b, c, and the diagonal pressures Pxx, Pyy, Pzz.

Drift (`relative_drift`): slope of a least-squares line through the series,
times its length, over max(|mean|, floor), i.e. the fractional change. It is
checked periodically (`windowed_drift`): per window of `window` frames, and a
series counts as settled when its last `windows_required` windows are within
the threshold, so the steep first few hundred steps after a fresh velocity
draw don't count against it. One dimensionless threshold covers all series;
the floor keeps a series that fluctuates around zero (pressure in an NPT run
at 0 GPa) from dividing by ~0.

Each segment runs in its own folder `{run_root}/segment_NNNN`. That is needed:
CreateLammpsMDInput copies the restart it reads into the run folder (the same
path would be copied onto itself), and with identical inputs the executor
cache would replay an earlier segment instead of running a new one.
"""

from __future__ import annotations

from aiflow.core import as_function_node
from aiflow.core.groups import group_node

#: Name of the restart file each segment writes into its own folder.
RESTART_FILENAME = "equilibration.restart"


def relative_drift(values, steps=None, floor: float = 0.0) -> float:
    """Fractional change of `values` over the segment, from a linear fit.

    `slope * (steps[-1] - steps[0]) / max(|mean|, floor)`, where `slope` is
    the least-squares slope of `values` against `steps` (frame index if
    `steps` is None). The result does not depend on the time unit. `floor`
    (same unit as `values`) is the smallest scale used, for series whose
    mean can be ~0. Returns 0.0 for fewer than 2 frames or a zero-length
    segment; raises if the scale is 0 (mean 0 and floor 0).
    """
    import numpy as np

    y = np.asarray(values, dtype=float).ravel()
    if y.size < 2:
        return 0.0
    x = np.arange(y.size, dtype=float) if steps is None else np.asarray(steps, float)
    x = x.ravel()
    if x.shape != y.shape:
        raise ValueError(
            f"values and steps differ in length ({y.size} vs {x.size} frames)"
        )
    span = float(x[-1] - x[0])
    if span == 0.0:
        return 0.0
    slope = float(np.polyfit(x, y, 1)[0])
    scale = max(abs(float(y.mean())), float(floor))
    # A mean that is zero to within rounding of the data counts as zero.
    if scale <= 1e-12 * float(np.abs(y).max()) or scale == 0.0:
        raise ValueError(
            "relative_drift: the series has mean 0 and floor is 0; give a floor"
        )
    return slope * span / scale


def windowed_drift(values, steps=None, window: int = 10, floor: float = 0.0) -> list:
    """`relative_drift` of each consecutive, non-overlapping window of
    `window` frames, oldest first.

    The drift is checked periodically rather than over the whole segment,
    so the steep start of a run (the first few hundred steps after a fresh
    velocity draw) shows up only in the first windows and does not mask a
    settled end. Leftover frames at the start (when the frame count is not a
    multiple of `window`) are dropped, so the last window always ends at the
    last frame. Fewer than `window` frames: one window over all of them.
    """
    import numpy as np

    y = np.asarray(values, dtype=float).ravel()
    x = np.arange(y.size, dtype=float) if steps is None else np.asarray(steps, float)
    x = x.ravel()
    if x.shape != y.shape:
        raise ValueError(
            f"values and steps differ in length ({y.size} vs {x.size} frames)"
        )
    window = int(window)
    if window < 2:
        raise ValueError(f"window must be >= 2 frames, got {window}")
    if y.size <= window:
        return [relative_drift(y, x, floor=floor)]
    start = y.size % window
    return [
        relative_drift(y[i : i + window], x[i : i + window], floor=floor)
        for i in range(start, y.size, window)
    ]


@as_function_node(["working_directory", "restart_file", "segment_next"])
def SegmentPaths(run_root: str, segment: int = 0):
    """`{run_root}/segment_{segment:04d}`, the restart file this segment
    writes there, and segment + 1 (carry it into `segment`)."""
    import os

    working_directory = os.path.join(str(run_root), f"segment_{int(segment):04d}")
    restart_file = os.path.join(working_directory, RESTART_FILENAME)
    segment_next = int(segment) + 1
    return working_directory, restart_file, segment_next


@as_function_node(
    ["temperatures", "energies", "box_lengths", "pressures", "steps", "structure"]
)
def MDSegmentSeries(md_output, structure=None):
    """Time series of one MD segment, from ParseLammpsOutput's OutputCalcMD.

    Returns, one row per dump/thermo frame:
    - `temperatures` (n,) [K]
    - `energies` (n,) potential energy [eV]
    - `box_lengths` (n, 3): |a|, |b|, |c| of the cell [A]
    - `pressures` (n, 3): Pxx, Pyy, Pzz [GPa]
    - `steps` (n,): MD step of each frame
    - `structure`: `structure` (the segment's input structure) with the last
      frame's positions and cell, for viewing; None if no structure is given.
    """
    import numpy as np

    temperatures = np.asarray(md_output.temperatures, dtype=float)
    energies = np.asarray(md_output.energies_pot, dtype=float)
    cells = np.asarray(md_output.cells, dtype=float)
    box_lengths = np.linalg.norm(cells, axis=-1)
    p = np.asarray(md_output.pressures, dtype=float)
    pressures = np.stack([p[:, 0, 0], p[:, 1, 1], p[:, 2, 2]], axis=1)
    steps = np.asarray(md_output.steps)
    n = len(temperatures)
    for name, arr in (
        ("energies", energies),
        ("box_lengths", box_lengths),
        ("pressures", pressures),
        ("steps", steps),
    ):
        if len(arr) != n:
            raise ValueError(
                f"MDSegmentSeries: {name} has {len(arr)} frames, temperatures {n}"
            )
    if structure is not None:
        structure = structure.copy()
        structure.set_cell(cells[-1], scale_atoms=False)
        structure.set_positions(np.asarray(md_output.positions)[-1])
    return temperatures, energies, box_lengths, pressures, steps, structure


@as_function_node(["proceed", "drifts"])
def ProceedWhileDrifting(
    temperatures=None,
    energies=None,
    box_lengths=None,
    pressures=None,
    steps=None,
    threshold: float = 0.01,
    window: int = 10,
    windows_required: int = 2,
    pressure_floor: float = 0.1,
):
    """Condition for WhileLoop: proceed (run another segment) while any
    monitored series is still drifting.

    Series: temperature, potential energy, box lengths a, b, c, and pressures
    Pxx, Pyy, Pzz (MDSegmentSeries' outputs; WhileLoop fills them by name).
    The drift is checked periodically (`windowed_drift`): each consecutive
    window of `window` frames gets its own relative drift (fractional change
    over the window, from a linear fit against `steps`). A series is settled
    when its last `windows_required` windows are all within `threshold`, so
    the steep start of a run is not held against it. `pressure_floor` [GPa]
    is the smallest pressure scale, so a pressure fluctuating around 0 is
    judged by its change relative to the floor.

    Returns `proceed` (True while any series is not settled) and the drifts
    (dict: series -> list of window drifts, oldest first).
    """
    import numpy as np

    series = {"temperature": temperatures, "energy": energies}
    floors = {"temperature": 0.0, "energy": 0.0}
    for k, axis in enumerate("abc"):
        series[f"box_{axis}"] = (
            None if box_lengths is None else np.asarray(box_lengths)[:, k]
        )
        floors[f"box_{axis}"] = 0.0
    for k, comp in enumerate(("xx", "yy", "zz")):
        series[f"P{comp}"] = None if pressures is None else np.asarray(pressures)[:, k]
        floors[f"P{comp}"] = float(pressure_floor)
    missing = [k for k, v in series.items() if v is None]
    if missing:
        raise ValueError(f"ProceedWhileDrifting: no data for {missing}")
    n_req = int(windows_required)
    if n_req < 1:
        raise ValueError(f"windows_required must be >= 1, got {windows_required}")
    drifts = {
        k: windowed_drift(v, steps, window=window, floor=floors[k])
        for k, v in series.items()
    }
    # Fewer windows than required: not settled yet (too little data to judge).
    settled = {
        k: len(d) >= n_req and all(abs(x) <= float(threshold) for x in d[-n_req:])
        for k, d in drifts.items()
    }
    proceed = not all(settled.values())
    print(
        "ProceedWhileDrifting (last window): "
        + ", ".join(f"{k} {d[-1]:+.2e}" for k, d in drifts.items())
        + f" | threshold {threshold:g}, last {n_req} window(s) of {int(window)} frames"
        + (
            f" -> another segment (not settled: {[k for k, s in settled.items() if not s]})"
            if proceed
            else " -> equilibrated"
        )
    )
    return proceed, drifts


@group_node(
    "temperatures",
    "energies",
    "box_lengths",
    "pressures",
    "steps",
    "structure",
    "restart_file",
    "segment_next",
    "working_directory",
)
def MDEquilibrationSegment(
    structure,
    potential,
    calc_md,
    run_root,
    segment=0,
    read_restart_filename="",
    lmp_command=None,
    cores=1,
):
    """One equilibration segment (body for WhileLoop): an MD run with the
    existing LAMMPS chain, started from `read_restart_filename` if given
    (else from `structure` with a fresh velocity draw), writing a restart.

    SegmentPaths -> CreateLammpsStructure -> CreateLammpsMDInput
    (calc_dataclass=calc_md, read/write restart) -> RunLammpsBase (no
    executor: the loop or executor_for_body places it) -> ParseLammpsOutput
    -> MDSegmentSeries.

    Carry in WhileLoop: "restart_file -> read_restart_filename,
    segment_next -> segment". `calc_md` is an InputCalcMD (temperature,
    n_ionic_steps = segment length, pressure None for NVT or a value for
    NPT, ...). `lmp_command` None: `mpiexec -n cores lmp_mpi`.
    """
    from aiflow.core import Workflow

    from aiflow_nodes.atomistic.engine.lammps import (
        CreateLammpsMDInput,
        CreateLammpsStructure,
        ParseLammpsOutput,
        RunLammpsBase,
    )

    wf = Workflow("md_equilibration_segment")
    wf.Paths = SegmentPaths(run_root=run_root, segment=segment)
    wf.LammpsStructure = CreateLammpsStructure(
        structure=structure,
        potential=potential,
        working_directory=wf.Paths.outputs.working_directory,
    )
    wf.MDInput = CreateLammpsMDInput(
        io_bundle=wf.LammpsStructure,
        calc_dataclass=calc_md,
        read_restart_filename=read_restart_filename,
        write_restart_filename=wf.Paths.outputs.restart_file,
    )
    wf.Run = RunLammpsBase(
        io_bundle=wf.MDInput, lmp_command=lmp_command, threads_per_core=cores
    )
    wf.Parse = ParseLammpsOutput(io_bundle=wf.Run.outputs.io_bundle)
    wf.Series = MDSegmentSeries(md_output=wf.Parse, structure=structure)
    return (
        wf.Series.outputs.temperatures,
        wf.Series.outputs.energies,
        wf.Series.outputs.box_lengths,
        wf.Series.outputs.pressures,
        wf.Series.outputs.steps,
        wf.Series.outputs.structure,
        wf.Paths.outputs.restart_file,
        wf.Paths.outputs.segment_next,
        wf.Paths.outputs.working_directory,
    )


@as_function_node(
    [
        "time",
        "temperature",
        "energy",
        "Pxx",
        "Pyy",
        "Pzz",
        "Lx",
        "Ly",
        "Lz",
        "segment_starts",
    ]
)
def ConcatSegmentSeries(history, time_step: float = 1.0):
    """The whole equilibration as continuous series, from WhileLoop's
    `history` (one row per segment; `record` must include temperatures,
    energies, box_lengths, pressures and steps).

    Each segment restarts at step 0 (`reset_timestep 0`), so its steps are
    offset by the end step of the segments before it. A follow-on segment's
    first frame is the restart state, i.e. the previous segment's last frame,
    so it is dropped. `time` is in ps (`time_step` in fs, as InputCalcMD's).
    Returns time, T [K], potential energy [eV], Pxx/Pyy/Pzz [GPa], box
    lengths Lx/Ly/Lz [A] (|a|, |b|, |c|), and the start time of each segment.
    """
    import numpy as np

    needed = ("temperatures", "energies", "box_lengths", "pressures", "steps")
    missing = [c for c in needed if c not in history.columns]
    if missing:
        raise ValueError(
            f"ConcatSegmentSeries: history has no {missing}; add them to the "
            "WhileLoop's `record`"
        )
    rows = history.sort_values("iteration") if "iteration" in history else history
    parts = {k: [] for k in needed}
    segment_starts = []
    offset = 0.0
    for i, (_, row) in enumerate(rows.iterrows()):
        steps = np.asarray(row["steps"], dtype=float)
        first = 0 if i == 0 else 1  # follow-on: first frame = previous last
        segment_starts.append((offset + steps[0]) * float(time_step) / 1000.0)
        parts["steps"].append(offset + steps[first:])
        for k in ("temperatures", "energies", "box_lengths", "pressures"):
            parts[k].append(np.asarray(row[k], dtype=float)[first:])
        offset += steps[-1]
    steps = np.concatenate(parts["steps"])
    time = steps * float(time_step) / 1000.0
    temperature = np.concatenate(parts["temperatures"])
    energy = np.concatenate(parts["energies"])
    box = np.concatenate(parts["box_lengths"])
    p = np.concatenate(parts["pressures"])
    return (
        time,
        temperature,
        energy,
        p[:, 0],
        p[:, 1],
        p[:, 2],
        box[:, 0],
        box[:, 1],
        box[:, 2],
        np.asarray(segment_starts),
    )
