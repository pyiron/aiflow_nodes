from typing import Literal

from aiflow.core import as_function_node


@as_function_node
def ExtractCalphyTrajectory(
    diagnostics,
    direction: Literal["forward", "backward", "both"] = "forward",
    iteration: int = 0,
    stride: int = 1,
):
    """Read the MD snapshots calphy dumped during a reversible-scaling sweep.

    calphy writes one frame every ``n_print_steps`` to
    ``traj.ts.<direction>_<iteration>.dat`` in its simulation folder.  This node
    reads them back as ASE ``Atoms`` with the correct chemical species (LAMMPS
    atom types are mapped onto the element order calphy used), and attaches to
    every frame the scaling parameter lambda in force when it was written and
    the effective temperature ``T = temperature / lambda`` it samples.  The
    sweep is out of equilibrium (lambda changes every step), so these frames
    are for inspecting the run (e.g. spotting a phase change), not for
    free-energy perturbation: for that, sample an equilibrium NPT run at the
    target temperature with ``SelectUncorrelatedSnapshots``.

    Parameters
    ----------
    diagnostics : CalphyDiagnostics
        The ``diagnostics`` output of a calphy ``...FreeEnergyWithTemp`` node;
        only its ``simfolder`` is used.
    direction : str
        ``"forward"``, ``"backward"`` or ``"both"`` switching sweeps.
    iteration : int
        Switching iteration to read (calphy counts from 1); ``0`` reads all.
    stride : int
        Keep every ``stride``-th frame.

    Returns
    -------
    trajectory : list[Atoms]
        Snapshots; ``atoms.info`` holds ``step``, ``lambda``, ``temperature``,
        ``direction`` and ``iteration`` (effective temperature in K and
        scaling parameter of each snapshot).
    """
    import os

    import numpy as np
    import yaml
    from ase.io import read

    simfolder = getattr(diagnostics, "simfolder", None)
    if simfolder is None and isinstance(diagnostics, dict):
        simfolder = diagnostics.get("simfolder")
    if not simfolder or not os.path.isdir(simfolder):
        raise FileNotFoundError(
            f"calphy simulation folder {simfolder!r} not found; the trajectory "
            "can only be read where the calphy run directory is accessible."
        )
    if direction not in ("forward", "backward", "both"):
        raise ValueError(f"direction must be forward/backward/both, got {direction!r}")
    stride = max(int(stride), 1)

    with open(os.path.join(simfolder, "input_file.yaml")) as fh:
        calculation = yaml.safe_load(fh)["calculations"][0]
    elements = list(np.atleast_1d(calculation["element"]))
    t0 = float(np.atleast_1d(calculation["temperature"]).astype(float)[0])
    n_print_steps = int(calculation.get("n_print_steps") or 0)
    if n_print_steps <= 0:
        raise ValueError(
            "calphy dumped no trajectory (n_print_steps = 0); set "
            "InputClass.n_print_steps > 0 and re-run."
        )

    directions = ["forward", "backward"] if direction == "both" else [direction]
    trajectory, temperatures, lambdas = [], [], []
    for drc in directions:
        prefix = f"traj.ts.{drc}_"
        available = sorted(
            int(name[len(prefix) : -len(".dat")])
            for name in os.listdir(simfolder)
            if name.startswith(prefix)
            and name.endswith(".dat")
            and name[len(prefix) : -len(".dat")].isdigit()
        )
        iterations = available if not iteration else [int(iteration)]
        if not iterations:
            raise FileNotFoundError(f"no {prefix}*.dat files in {simfolder}")
        for it in iterations:
            traj_file = os.path.join(simfolder, f"{prefix}{it}.dat")
            ts_file = os.path.join(simfolder, f"ts.{drc}_{it}.dat")
            if not os.path.isfile(traj_file):
                raise FileNotFoundError(
                    f"{traj_file} not found; available iterations {available}"
                )
            frames = read(traj_file, index=":", format="lammps-dump-text")
            lam = np.loadtxt(ts_file, usecols=3, comments="#")
            lam = np.atleast_1d(lam)
            steps = np.minimum(np.arange(len(frames)) * n_print_steps, len(lam) - 1)
            for k in range(0, len(frames), stride):
                atoms = frames[k]
                # ASE either returns raw LAMMPS types (1..n_types) or, when the
                # dump carries an element/mass column, already-guessed atomic
                # numbers.  Only remap in the first case.
                numbers = atoms.get_atomic_numbers()
                symbols = atoms.get_chemical_symbols()
                if set(symbols) <= set(elements):
                    pass  # species already resolved by ASE
                elif numbers.min() >= 1 and numbers.max() <= len(elements):
                    atoms.set_chemical_symbols([elements[t - 1] for t in numbers])
                else:
                    raise ValueError(
                        f"cannot map dump species {sorted(set(symbols))} / types "
                        f"{sorted(set(numbers.tolist()))} onto calphy elements {elements}"
                    )
                atoms.calc = None
                lam_k = float(lam[steps[k]])
                temp_k = t0 / lam_k
                atoms.info.update(
                    {
                        "step": int(steps[k]),
                        "lambda": lam_k,
                        "temperature": temp_k,
                        "direction": drc,
                        "iteration": int(it),
                    }
                )
                trajectory.append(atoms)
                temperatures.append(temp_k)
                lambdas.append(lam_k)
    return trajectory
