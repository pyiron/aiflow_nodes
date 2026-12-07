from functools import lru_cache
from typing import Literal

from aiflow.core import as_function_node


@as_function_node("engine")
def EMT():
    from ase.calculators.emt import EMT

    from aiflow_nodes.atomistic.engine.generic import OutputEngine

    out = OutputEngine(calculator=EMT())

    return out


GraceModel = Literal[
    "GRACE-1L-MP-r6",
    "GRACE-2L-MP-r5",
    "GRACE-2L-MP-r6",
    "GRACE-FS-OAM",
    "GRACE-1L-OAM",
    "GRACE-2L-OAM",
    "GRACE-FS-OMAT",
    "GRACE-1L-OMAT",
    "GRACE-2L-OMAT",
    "GRACE-1L-OMAT-medium-base",
    "GRACE-1L-OMAT-medium-ft-E",
    "GRACE-1L-OMAT-medium-ft-AM",
    "GRACE-1L-OMAT-large-base",
    "GRACE-1L-OMAT-large-ft-E",
    "GRACE-1L-OMAT-large-ft-AM",
    "GRACE-2L-OMAT-medium-base",
    "GRACE-2L-OMAT-medium-ft-E",
    "GRACE-2L-OMAT-medium-ft-AM",
    "GRACE-2L-OMAT-large-base",
    "GRACE-2L-OMAT-large-ft-E",
    "GRACE-2L-OMAT-large-ft-AM",
]


@as_function_node("engine")
@lru_cache
def GRACE(model: GraceModel = "GRACE-FS-OAM", use_symmetry: bool = True):
    """Universal Graph Atomic Cluster Expansion models.

    Parameters
    ----------
    model : GraceModel, optional
        Model identifier, default ``"GRACE-FS-OAM"``.
    use_symmetry : bool, optional
        Whether to use symmetry optimizations.

    Returns
    -------
    engine
        ``OutputEngine`` holding the initialised GRACE calculator.  The
        ``lru_cache`` keeps the loaded model in memory across calls, which
        dominates the cost of using GRACE at all.
    """
    import hashlib
    import os

    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    from tensorpotential.calculator import grace_fm

    from aiflow_nodes.atomistic.engine.generic import OutputEngine

    # A stable engine_id lets node_inputs_to_jsongroup contribute a reproducible
    # hash without pickling the calculator, which is neither cheap nor picklable.
    eid = int(
        hashlib.sha256(f"GRACE:{model}:{use_symmetry}".encode()).hexdigest()[:8], 16
    )
    out = OutputEngine(calculator=grace_fm(model), engine_id=eid)
    return out


@as_function_node("models")
def GraceModelList(name_filter: str = "", download: bool = True):
    """The GRACE foundation models, optionally only those whose name contains a text.

    Use it to sweep over models (``IterToDataFrame(input_label="model")``).  With
    ``download`` the model files are fetched into the local GRACE cache now,
    here, so that jobs on compute nodes without internet access find them.

    Parameters
    ----------
    name_filter : str
        Keep the models whose name contains this text, e.g. ``"OMAT"`` or one
        full name for a trial run.  Empty keeps all.
    download : bool
        Download the files of the selected models that are not cached yet.

    Returns
    -------
    models : list[str]
        Model names accepted by ``GRACE`` and ``GraceEnergies``.
    """
    from typing import get_args

    from aiflow_nodes.atomistic.engine.ase import GraceModel

    models = [name for name in get_args(GraceModel) if name_filter in name]
    if not models:
        raise ValueError(f"No GRACE model name contains {name_filter!r}")
    if download:
        from tensorpotential.calculator.foundation_models import (
            get_or_download_model,
        )

        for name in models:
            get_or_download_model(name)
    return models


@as_function_node("energies")
def GraceEnergies(structures: list, model: GraceModel = "GRACE-FS-OAM"):
    """Potential energy of every structure with one GRACE model.

    The calculator is built inside the node from the model *name*: a GRACE
    (TensorFlow) calculator can neither be pickled nor forked, so it cannot be
    handed to a Slurm job.  One call, one model, one job.

    Parameters
    ----------
    structures : list[Atoms]
        Structures to evaluate; they are copied, the inputs are left untouched.
    model : GraceModel
        Model name.

    Returns
    -------
    energies : list[float]
        Total potential energies in eV, in the order of *structures*.
    """
    import os

    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    from tensorpotential.calculator import grace_fm

    calculator = grace_fm(model)
    energies = []
    for structure in structures:
        atoms = structure.copy()
        atoms.calc = calculator
        energies.append(float(atoms.get_potential_energy()))
    return energies


@as_function_node
def GraceNPTSnapshots(
    structure,
    model: GraceModel = "GRACE-2L-OMAT-medium-base",
    temperature: float = 300.0,
    pressure: float = 0.0,
    timestep_fs: float = 2.0,
    n_equilibration: int = 2000,
    n_snapshots: int = 3,
    snapshot_interval: int = 500,
    seed: int = 0,
    tdamp_fs: float = 100.0,
    pdamp_fs: float = 500.0,
    trace_interval: int = 50,
):
    """NPT molecular dynamics with a GRACE model, returning decorrelated snapshots.

    Starts from *structure* with Maxwell-Boltzmann velocities drawn with *seed*,
    runs ``n_equilibration`` steps of Martyna-Tobias-Klein NPT (a fully flexible
    cell, so a monoclinic cell may deform) and keeps ``n_snapshots`` snapshots,
    the first at the end of the equilibration and the rest ``snapshot_interval``
    steps apart.  Sweep ``seed`` over many cores for independent replicas: GRACE
    on CPU scales poorly with threads, so one core per trajectory is the
    efficient way to use a node.  The calculator is built inside the node from
    the model name, as a TensorFlow calculator cannot be sent to a Slurm job.

    Parameters
    ----------
    structure : Atoms
        Starting supercell.
    model : GraceModel
        GRACE model name.
    temperature : float
        Target temperature in K.
    pressure : float
        Target pressure in GPa.
    timestep_fs, tdamp_fs, pdamp_fs : float
        Time step, thermostat and barostat damping times in fs.
    n_equilibration : int
        Steps before the first snapshot.
    n_snapshots, snapshot_interval : int
        Number of snapshots and the steps between them.
    seed : int
        Seed of the initial velocities; the replica label.
    trace_interval : int
        Steps between rows of the returned trace.

    Returns
    -------
    snapshots : list[Atoms]
        Plain structures; ``atoms.info`` holds ``step``, ``energy_pot`` (eV, the
        GRACE energy), ``temperature`` (K) and ``seed``.
    trace : dict[str, list]
        Columns ``seed, step, epot_per_atom, temperature, volume_per_atom`` and
        the cell parameters ``a, b, c, alpha, beta, gamma``, to check
        equilibration and that the structure did not transform.  A dict, not a
        DataFrame, because ``IterToDataFrame`` spreads DataFrame outputs into
        rows; ``CombineReplicas`` turns the dicts into one DataFrame.
    """
    import os

    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import numpy as np
    from ase import units
    from ase.md.nose_hoover_chain import MTKNPT
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from tensorpotential.calculator import grace_fm

    atoms = structure.copy()
    atoms.calc = grace_fm(model)
    MaxwellBoltzmannDistribution(
        atoms, temperature_K=temperature, rng=np.random.default_rng(seed)
    )
    Stationary(atoms)
    dyn = MTKNPT(
        atoms,
        timestep=timestep_fs * units.fs,
        temperature_K=temperature,
        pressure_au=pressure * units.GPa,
        tdamp=tdamp_fs * units.fs,
        pdamp=pdamp_fs * units.fs,
    )

    rows = []

    def record():
        a, b, c, alpha, beta, gamma = atoms.cell.cellpar()
        rows.append(
            {
                "seed": seed,
                "step": dyn.nsteps,
                "epot_per_atom": atoms.get_potential_energy() / len(atoms),
                "temperature": atoms.get_temperature(),
                "volume_per_atom": atoms.get_volume() / len(atoms),
                "a": a,
                "b": b,
                "c": c,
                "alpha": alpha,
                "beta": beta,
                "gamma": gamma,
            }
        )

    dyn.attach(record, interval=trace_interval)
    snapshots = []
    dyn.run(n_equilibration)
    for i in range(n_snapshots):
        if i:
            dyn.run(snapshot_interval)
        snapshot = atoms.copy()
        snapshot.info = {
            "step": dyn.nsteps,
            "energy_pot": float(atoms.get_potential_energy()),
            "temperature": float(atoms.get_temperature()),
            "seed": seed,
        }
        snapshots.append(snapshot)
    trace = {key: [row[key] for row in rows] for key in rows[0]}
    return snapshots, trace


@as_function_node("engine")
def LammpsEngine(potential: str, resource_path: str = None):
    """A LAMMPS potential from the interatomic-potentials repository, as an engine.

    Wraps ``ase.calculators.lammpslib.LAMMPSlib`` around the same catalogue
    entry the calphy and LAMMPS nodes take by name, so an ASE-driven node and a
    LAMMPS-driven one can be given *the same* potential.  Without this,
    ``EstimateCalphyTemperatureRange`` (which needs an ASE calculator) could
    only be paired with a different potential from the one
    ``SolidFreeEnergyWithTemp`` runs — and a temperature window is only valid
    for the potential it was measured with.

    Parameters
    ----------
    potential : str
        Catalogue name, e.g. ``"1999--Mishin-Y--Al--LAMMPS--ipr1"``.  Use
        ``ListPotentials`` to see what is available for a structure.
    resource_path : str, optional
        Override for the potential resource directory.

    Returns
    -------
    engine
        ``OutputEngine`` holding a ``LAMMPSlib`` calculator.  LAMMPS atom types
        are numbered in the order the catalogue lists ``Species``, which is the
        order its ``pair_coeff`` line uses.
    """
    import hashlib

    from ase.calculators.lammpslib import LAMMPSlib

    from aiflow_nodes.atomistic.engine.generic import OutputEngine
    from aiflow_nodes.atomistic.engine.lammps import get_usable_potential_by_name

    entry = get_usable_potential_by_name(
        potential_name=potential, resource_path=resource_path
    )
    species = list(entry["Species"])
    calc = LAMMPSlib(
        lmpcmds=list(entry["Config"]),
        atom_types={element: i + 1 for i, element in enumerate(species)},
        keep_alive=True,
        log_file=None,
    )
    # Stable across sessions, so cached results keyed on this engine stay valid.
    eid = int(hashlib.sha256(f"LAMMPSlib:{potential}".encode()).hexdigest()[:8], 16)
    out = OutputEngine(calculator=calc, engine_id=eid)
    return out


@as_function_node("engine")
def Ace(potential_file, use_symmetry: bool = True):
    """Atomic Cluster Expansion potential read from a ``.yaml``/``.yace`` file."""
    from logging import ERROR

    from pyace import PyACECalculator
    from pyiron_snippets.logger import logger

    from aiflow_nodes.atomistic.engine.generic import OutputEngine

    calc = PyACECalculator(potential_file)
    logger.setLevel(ERROR)
    out = OutputEngine(calculator=calc)
    return out
