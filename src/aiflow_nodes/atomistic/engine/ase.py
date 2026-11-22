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
