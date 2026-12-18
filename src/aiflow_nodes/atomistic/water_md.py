"""MD of TIP3P water and snapshots from its trajectory."""

from aiflow.core import as_function_node, group_node


@as_function_node
def MDSnapshots(
    md,
    time_step: float = 1.0,
    equilibration: float = 0.0,
    spacing: float = 1.0,
):
    """Structures from an MD trajectory: after equilibration and far apart in time.

    Takes the first frame at or after `equilibration`, then every following
    frame that is at least `spacing` later than the one taken last. Snapshots
    further apart than the time in which the structure of the liquid loses its
    memory are statistically independent; for liquid water at 300 K that is a
    few picoseconds at most. Only the frames written to the trajectory (the
    `n_print` of the MD input) can be taken.

    Args:
        md (OutputCalcMD): result of an MD run, with positions, cells, steps
            and species of every frame
        time_step (float): MD time step in fs, to turn the steps into times
        equilibration (float): leave out everything before this time in ps
        spacing (float): smallest time between two snapshots in ps
    Returns:
        DataFrame: one row per snapshot, with the columns ``structure`` (a
            periodic Atoms object with the cell of that frame), ``step`` and
            ``time_ps``
    """
    import numpy as np
    import pandas as pd
    from ase import Atoms

    steps = np.asarray(md.steps)
    positions = np.asarray(md.positions)
    cells = np.asarray(md.cells)
    time = steps * time_step * 1e-3  # fs to ps

    tolerance = 1e-9
    chosen = []
    for frame, t in enumerate(time):
        if t < equilibration - tolerance:
            continue
        if not chosen or t - time[chosen[-1]] >= spacing - tolerance:
            chosen.append(frame)
    if not chosen:
        raise ValueError(
            f"No frame at or after {equilibration} ps: the trajectory ends at "
            f"{time[-1]:.4g} ps."
        )

    symbols = list(md.species)
    structures = [
        Atoms(symbols, positions=positions[k], cell=cells[k], pbc=True) for k in chosen
    ]
    snapshots = pd.DataFrame(
        {"structure": structures, "step": steps[chosen], "time_ps": time[chosen]}
    )
    return snapshots


@group_node("md")
def TIP3PWaterMD(
    n_molecules: int = 343,
    temperature: float = 300.0,
    pressure: float = 1.01325e-4,
    n_steps: int = 200_000,
    time_step: float = 0.5,
    n_print: int = 1000,
    seed: int = 42,
    working_directory: str = "./tip3p_water_md",
):
    """LAMMPS MD of bulk TIP3P water in the NPT ensemble.

    Starts from `n_molecules` molecules on a cubic lattice at 1 g/cm3, which
    melts during the run, so leave out the first picoseconds when taking
    snapshots. The model is flexible TIP3P (harmonic O-H bonds and H-O-H
    angle), hence the short time step, with PPPM electrostatics, and the
    Lennard-Jones parameters of the original TIP3P (Jorgensen et al., 1983).
    At 300 K and 1 atm it gives a density of about 1.0 g/cm3 and the first
    O-O peak at 2.7 Å.

    Needs LAMMPS: the command is taken from ``ASE_LAMMPSRUN_COMMAND``.

    Args:
        n_molecules (int): number of molecules; has to be a cube (216, 343,
            512, ...), because the start is a lattice of n x n x n cells
        temperature (float): in K
        pressure (float): in GPa, the default is 1 atm
        n_steps (int): number of MD steps
        time_step (float): in fs
        n_print (int): write a frame every `n_print` steps
        seed (int): seed of the initial velocities
        working_directory (str): where LAMMPS runs and writes its files

    Returns the trajectory as an ``OutputCalcMD``.
    """
    from aiflow.core import Workflow

    from aiflow_nodes.atomistic.calculator.data import InputCalcMD
    from aiflow_nodes.atomistic.engine.lammps import (
        CreateLammpsMDInput,
        CreateLammpsStructure,
        ParseLammpsOutput,
        RunLammpsCalculation,
    )
    from aiflow_nodes.electrochemistry.structure.build import build_water
    from aiflow_nodes.electrochemistry.structure.equilibrate import WaterPotential

    inner = Workflow("TIP3PWaterMD")
    inner.Water = build_water(n_mols=n_molecules)
    inner.Potential = WaterPotential(epsilon_oo=0.1521, sigma_oo=3.1507)
    inner.Calc = InputCalcMD(
        temperature=temperature,
        pressure=pressure,
        n_ionic_steps=n_steps,
        n_print=n_print,
        time_step=time_step,
        seed=seed,
    )
    inner.Structure = CreateLammpsStructure(
        structure=inner.Water,
        potential=inner.Potential.outputs.water_potential,
        working_directory=working_directory,
        bond_dict=inner.Potential.outputs.bond_dict,
    )
    inner.Input = CreateLammpsMDInput(
        io_bundle=inner.Structure, calc_dataclass=inner.Calc
    )
    inner.Run = RunLammpsCalculation(io_bundle=inner.Input, debug=False, executor=None)
    inner.Parse = ParseLammpsOutput(io_bundle=inner.Run.outputs.io_bundle)
    return inner.Parse
