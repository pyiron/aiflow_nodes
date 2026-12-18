"""Melting temperature of ice by direct coexistence of ice and liquid water.

An ice slab with a liquid slab next to it is run at constant pressure at several
temperatures.  Above the melting temperature the ice melts, below it the liquid
freezes; the temperature where the ice fraction stops changing is the melting
temperature.  Water has no atomic liquid reference, so this replaces the
free-energy crossing of ``MeltingTemperature``.

LAMMPS is found through ``ASE_LAMMPSRUN_COMMAND`` (the repository's convention,
for example ``/path/to/lmp``) or ``lmp`` on the PATH.  Each run uses one process,
so the temperatures of a sweep run side by side.
"""

import os

import numpy as np
from aiflow.core import as_function_node
from ase import Atoms

# Errington-Debenedetti order parameter coarse-grained over the first shell:
# a molecule counts as ice-like above this value.  Calibrated with the ACE potential
# on 576 molecules each of ice at 250 K (every molecule above 0.917) and of liquid
# at 280 K (mean 0.64, 99.85% below 0.9).
ICE_THRESHOLD = 0.9
SHELL = 3.5  # Å, the coarse-graining radius around an oxygen


def _lammps_command() -> list[str]:
    import shlex
    import shutil

    command = os.environ.get("ASE_LAMMPSRUN_COMMAND")
    if command:
        return shlex.split(command)
    executable = shutil.which("lmp")
    if executable is None:
        raise RuntimeError(
            "LAMMPS was not found: put `lmp` on the PATH or set "
            "ASE_LAMMPSRUN_COMMAND to the command that starts it."
        )
    return [executable]


def _potential_path(potential_file: str) -> str:
    path = os.path.abspath(os.path.expanduser(potential_file))
    if not os.path.isfile(path):
        raise ValueError(
            f"Potential file {path} does not exist (a relative path starts at the "
            "working directory)."
        )
    return path


def _run_lammps(script: str, working_directory: str) -> None:
    import subprocess

    os.makedirs(working_directory, exist_ok=True)
    with open(os.path.join(working_directory, "in.lmp"), "w") as handle:
        handle.write(script)
    # One thread per run: the runs of a sweep share the machine, and OpenMP threads
    # that find no work slow every one of them down.
    environment = {
        **os.environ,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1"),
    }
    result = subprocess.run(
        [*_lammps_command(), "-in", "in.lmp", "-log", "log.lammps", "-screen", "none"],
        cwd=working_directory,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        log = os.path.join(working_directory, "log.lammps")
        tail = ""
        if os.path.isfile(log):
            with open(log) as handle:
                tail = "".join(handle.readlines()[-15:])
        raise RuntimeError(
            f"LAMMPS failed in {working_directory} (exit code {result.returncode}):\n"
            f"{tail}{result.stderr}"
        )


def _write_data(atoms: Atoms, path: str) -> None:
    from ase.io import write

    write(path, atoms, format="lammps-data", specorder=["H", "O"], masses=True)


def _read_data(path: str) -> Atoms:
    from ase.io import read

    atoms = read(path, format="lammps-data", style="atomic", Z_of_type={1: 1, 2: 8})
    atoms.pbc = True
    return atoms


def _header(potential: str, time_step: float) -> str:
    return (
        "units metal\nboundary p p p\natom_style atomic\n"
        f"pair_style pace\ntimestep {time_step}\n"
    )


def _pair_coeff(potential: str) -> str:
    return f"pair_coeff * * {potential} H O\n"


@as_function_node("interface")
def IceLiquidInterface(
    structure: Atoms,
    potential_file: str,
    liquid_fraction: float = 0.5,
    liquid_temperature: float = 450.0,
    ice_temperature: float = 100.0,
    n_steps: int = 20000,
    time_step: float = 0.0005,
    seed: int = 42,
    working_directory: str = "./ice_interface",
) -> Atoms:
    """Melt a slab in the middle of an ice cell to make two ice-liquid interfaces.

    The slab is centred in y, so y is the interface normal; the ice stays cold
    while the slab is heated, at constant volume.

    Args:
        structure (Atoms): proton-disordered ice in an orthorhombic cell, long in y
            (for example ``IceIh`` with ny larger than nx and nz)
        potential_file (str): ACE potential (.yace) with the elements H, O
        liquid_fraction (float): fraction of the cell length in y that is melted;
            1 melts the whole cell
        liquid_temperature (float): temperature of the melted slab in K
        ice_temperature (float): temperature of the rest in K
        n_steps (int): MD steps of the melting run
        time_step (float): time step in ps, 0.0005 (0.5 fs) for hydrogen
        seed (int): seed of the velocities and the thermostats; the same inputs and
            seed give the same structure
        working_directory (str): folder for the LAMMPS files
    Returns:
        Atoms: ice with a liquid slab, in the same cell; raises an error if the
            slab is still ice-like after the run
    """
    potential = _potential_path(potential_file)
    length = structure.cell.lengths()[1]
    low = 0.5 * length * (1.0 - liquid_fraction)
    high = 0.5 * length * (1.0 + liquid_fraction)
    wd = os.path.abspath(working_directory)
    os.makedirs(wd, exist_ok=True)
    wrapped = structure.copy()
    wrapped.wrap()
    _write_data(wrapped, os.path.join(wd, "ice.data"))
    script = (
        _header(potential, time_step)
        + "read_data ice.data\n"
        + _pair_coeff(potential)
        + f"region slab block INF INF {low} {high} INF INF units box\n"
        + "group liquid region slab\ngroup ice subtract all liquid\n"
        + f"velocity all create {ice_temperature} {seed} mom yes rot yes dist gaussian\n"
        + "fix nve all nve\n"
        + f"fix hot liquid langevin {liquid_temperature} {liquid_temperature} 0.1 {seed + 1} zero yes\n"
    )
    if liquid_fraction < 1.0:  # LAMMPS cannot thermostat an empty group
        script += f"fix cold ice langevin {ice_temperature} {ice_temperature} 0.1 {seed + 2} zero yes\n"
    script += f"run {n_steps}\nwrite_data interface.data\n"
    _run_lammps(script, wd)
    interface = _read_data(os.path.join(wd, "interface.data"))
    remaining = float(np.mean(_coarse_grained_order(interface) > ICE_THRESHOLD))
    if remaining > 1.0 - 0.6 * liquid_fraction:
        raise ValueError(
            f"The slab did not melt: {remaining:.2f} of the molecules are still "
            f"ice-like, where about {1.0 - liquid_fraction:.2f} is expected. A "
            "superheated crystal that is not liquid would freeze back at once and "
            "fake a high melting temperature. Raise liquid_temperature or n_steps."
        )
    return interface


def _coexistence(
    interface: Atoms,
    potential_file: str,
    temperature: float,
    pressure: float,
    n_steps: int,
    n_frames: int,
    time_step: float,
    seed: int,
    working_directory: str,
):
    import pandas as pd
    from ase.io import read

    potential = _potential_path(potential_file)
    wd = os.path.abspath(working_directory)
    os.makedirs(wd, exist_ok=True)
    wrapped = interface.copy()
    wrapped.wrap()
    _write_data(wrapped, os.path.join(wd, "start.data"))
    every = max(1, n_steps // n_frames)
    script = (
        _header(potential, time_step)
        + "read_data start.data\n"
        + _pair_coeff(potential)
        + f"velocity all create {temperature} {seed} mom yes rot yes dist gaussian\n"
        + f"fix npt all npt temp {temperature} {temperature} 0.1 "
        + f"aniso {pressure} {pressure} 1.0\n"
        + 'fix log all print 100 "$(step) $(temp) $(pe) $(vol) $(press) $(lx) $(ly) $(lz)" '
        + 'file thermo.dat screen no title "step temp pe vol press lx ly lz"\n'
        + f"dump frames all custom {every} frames.dump id type x y z\n"
        + "dump_modify frames sort id\n"
        + f"run {n_steps}\n"
    )
    _run_lammps(script, wd)
    frames = read(
        os.path.join(wd, "frames.dump"),
        index=":",
        format="lammps-dump-text",
        specorder=["H", "O"],
    )
    for frame in frames:
        frame.pbc = True
    thermo = pd.read_csv(os.path.join(wd, "thermo.dat"), sep=r"\s+", comment="#")
    thermo["time"] = thermo["step"] * time_step
    return frames, thermo


@as_function_node(["frames", "thermo"])
def IceLiquidCoexistence(
    interface: Atoms,
    potential_file: str,
    temperature: float,
    pressure: float = 1.0,
    n_steps: int = 100000,
    n_frames: int = 20,
    time_step: float = 0.0005,
    seed: int = 42,
    working_directory: str = "./ice_coexistence",
):
    """Run ice-liquid coexistence at constant temperature and pressure.

    The three cell lengths change independently, so the cell follows the ice
    lattice while the liquid adjusts.

    Args:
        interface (Atoms): ice with a liquid slab, from ``IceLiquidInterface``
        potential_file (str): ACE potential (.yace) with the elements H, O
        temperature (float): temperature in K
        pressure (float): pressure in bar
        n_steps (int): MD steps
        n_frames (int): number of equal intervals; n_frames + 1 frames are kept,
            the first being the starting configuration
        time_step (float): time step in ps
        seed (int): seed of the initial velocities
        working_directory (str): folder for the LAMMPS files
    Returns:
        frames (list[Atoms]): the saved configurations, at steps 0, n_steps / n_frames, ...
        thermo (DataFrame): step, temp, pe, vol, press, lx, ly, lz and time (ps)
    """
    frames, thermo = _coexistence(
        interface,
        potential_file,
        temperature,
        pressure,
        n_steps,
        n_frames,
        time_step,
        seed,
        working_directory,
    )
    return frames, thermo


def _tetrahedral_order(atoms: Atoms):
    """Per-molecule tetrahedral order parameter and the O-O pairs within SHELL."""
    from ase.neighborlist import neighbor_list

    oxygens = atoms[[a.index for a in atoms if a.symbol == "O"]]
    first, second, distance, vector = neighbor_list("ijdD", oxygens, 6.0)
    n = len(oxygens)
    q = np.zeros(n)
    for o in range(n):
        mine = np.where(first == o)[0]
        if len(mine) < 4:
            raise ValueError(f"Oxygen {o} has fewer than four neighbours within 6 Å.")
        nearest = mine[np.argsort(distance[mine])[:4]]
        unit = vector[nearest] / distance[nearest][:, None]
        cosines = unit @ unit.T
        pairs = cosines[np.triu_indices(4, k=1)]
        q[o] = 1.0 - 3.0 / 8.0 * np.sum((pairs + 1.0 / 3.0) ** 2)
    close = distance < SHELL
    return q, first[close], second[close]


def _coarse_grained_order(atoms: Atoms) -> np.ndarray:
    q, first, second = _tetrahedral_order(atoms)
    total = q.copy()
    count = np.ones(len(q))
    np.add.at(total, first, q[second])
    np.add.at(count, first, 1.0)
    return total / count


@as_function_node("fractions")
def IceFraction(
    structures: list[Atoms],
    threshold: float = ICE_THRESHOLD,
) -> np.ndarray:
    """Fraction of ice-like molecules in each configuration.

    A molecule is ice-like when its tetrahedral order parameter (Errington and
    Debenedetti), averaged over the oxygens within 3.5 Å, exceeds `threshold`.

    Args:
        structures (list[Atoms]): configurations of H2O molecules
        threshold (float): order parameter above which a molecule is ice-like
    Returns:
        np.ndarray: ice fraction of every configuration
    """
    return np.array(
        [np.mean(_coarse_grained_order(atoms) > threshold) for atoms in structures]
    )


@as_function_node("ice_fraction")
def IceCoexistenceSweep(
    interface: Atoms,
    potential_file: str,
    temperatures: list[float],
    pressure: float = 1.0,
    n_steps: int = 100000,
    n_frames: int = 20,
    time_step: float = 0.0005,
    threshold: float = ICE_THRESHOLD,
    seed: int = 42,
    max_workers: int = 8,
    working_directory: str = "./ice_coexistence",
):
    """Ice fraction against time at several temperatures, run side by side.

    Args:
        interface (Atoms): ice with a liquid slab, from ``IceLiquidInterface``
        potential_file (str): ACE potential (.yace) with the elements H, O
        temperatures (list[float]): temperatures in K
        pressure (float): pressure in bar
        n_steps (int): MD steps per temperature
        n_frames (int): number of equal intervals per temperature; the n_frames + 1
            frames include the starting configuration
        time_step (float): time step in ps
        threshold (float): order parameter above which a molecule is ice-like
        seed (int): seed of the initial velocities
        max_workers (int): number of LAMMPS runs at the same time
        working_directory (str): parent folder; each temperature gets its own
    Returns:
        DataFrame: temperature (K), time (ps) and ice_fraction of every frame
    """
    from concurrent.futures import ThreadPoolExecutor

    import pandas as pd

    def one(temperature):
        frames, thermo = _coexistence(
            interface,
            potential_file,
            temperature,
            pressure,
            n_steps,
            n_frames,
            time_step,
            seed,
            os.path.join(working_directory, f"T{temperature:g}"),
        )
        fractions = [
            np.mean(_coarse_grained_order(frame) > threshold) for frame in frames
        ]
        times = np.arange(len(frames)) * max(1, n_steps // n_frames) * time_step
        return pd.DataFrame(
            {"temperature": temperature, "time": times, "ice_fraction": fractions}
        )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        tables = list(pool.map(one, temperatures))
    ice_fraction = pd.concat(tables, ignore_index=True)
    return ice_fraction


@as_function_node(["T_melt", "T_error", "fig"])
def MeltingTemperatureFromRates(
    ice_fraction,
    skip: float = 0.2,
    significance: float = 3.0,
):
    """Melting temperature, bracketed by the runs in which the ice melts and grows.

    The ice fraction of every temperature is fitted by a straight line in time
    (without the first `skip` of the run, while the interface equilibrates). A run
    where the slope is below minus `significance` standard errors melts; where
    the ice stays or grows it does not. The melting temperature lies between the
    highest temperature that does not melt and the lowest one that does. If both
    of those have a clear slope it is found by linear interpolation of the two
    slopes, otherwise it is the middle of the bracket. A fit through all slopes
    is not used: below the melting temperature the ice fraction reaches 1 and
    the slopes saturate.

    Args:
        ice_fraction (DataFrame): temperature, time and ice_fraction columns, from
            ``IceCoexistenceSweep``
        skip (float): fraction of every run left out at its start
        significance (float): number of standard errors a slope must differ from
            zero by to count as melting or growing; the errors ignore the
            correlation of successive frames, so keep this generous
    Returns:
        T_melt (float): melting temperature in K, nan if the runs do not bracket
            it (no run melts, or the lowest temperature already melts)
        T_error (float): half the width of the bracket in K, nan as for T_melt
        fig: ice fraction against time, and the slope against temperature
    """
    import matplotlib.pyplot as plt

    temperatures, slopes, errors = [], [], []
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    for temperature, group in ice_fraction.groupby("temperature"):
        time = group["time"].to_numpy()
        fraction = group["ice_fraction"].to_numpy()
        keep = time >= time[0] + skip * (time[-1] - time[0])
        fit, covariance = np.polyfit(time[keep], fraction[keep], 1, cov=True)
        temperatures.append(temperature)
        slopes.append(fit[0])
        errors.append(np.sqrt(covariance[0, 0]))
        left.plot(time, fraction, label=f"{temperature:g} K")
    temperatures = np.array(temperatures)
    slopes = np.array(slopes)
    errors = np.array(errors)
    melts = slopes < -significance * errors
    grows = slopes > significance * errors

    t_melt = t_error = np.nan
    if melts.any():
        upper = int(np.argmax(melts))  # the lowest temperature that melts
        if upper > 0:
            lower = upper - 1
            t_error = 0.5 * (temperatures[upper] - temperatures[lower])
            if grows[lower]:
                weight = slopes[lower] / (slopes[lower] - slopes[upper])
                t_melt = temperatures[lower] + weight * (
                    temperatures[upper] - temperatures[lower]
                )
            else:
                t_melt = 0.5 * (temperatures[upper] + temperatures[lower])
    left.set_xlabel("Time (ps)")
    left.set_ylabel("Ice fraction")
    left.legend(frameon=False)
    right.errorbar(temperatures, slopes, yerr=significance * errors, fmt="o")
    right.axhline(0.0, color="grey", linewidth=0.5)
    if np.isfinite(t_melt):
        right.axvspan(t_melt - t_error, t_melt + t_error, color="grey", alpha=0.2)
        right.set_title(f"T_melt = {t_melt:.0f} +- {t_error:.0f} K")
    else:
        right.set_title("T_melt not bracketed")
    right.set_xlabel("Temperature (K)")
    right.set_ylabel("d(ice fraction)/dt (1/ps)")
    fig.tight_layout()
    return float(t_melt), float(t_error), fig
