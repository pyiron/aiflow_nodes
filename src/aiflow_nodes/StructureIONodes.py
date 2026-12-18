"""Structure file output (staging module).

`WriteStructure` writes one structure to a file with `ase.io.write`, e.g. a
crack specimen after `CutNotch` for viewing in OVITO (extxyz).
"""

from aiflow.core import as_function_node


@as_function_node("path")
def WriteStructure(
    structure,
    filename: str = "structure.extxyz",
    format: str | None = None,
):
    """Write `structure` (ASE Atoms or anything `to_ase` accepts) to
    `filename` with `ase.io.write` and return the absolute path.

    `format` None: taken from the extension (extxyz, xyz, cif, vasp,
    lammps-data, ...). extxyz keeps cell, pbc and per-atom arrays and is read
    by OVITO. A relative `filename` is relative to the directory the node runs
    in (the GUI kernel's working directory, or a job's folder on an executor).
    Missing parent directories are created; an existing file is overwritten.
    """
    import os

    from ase.io import write

    from aiflow_nodes.atomistic.structure._atoms import to_ase

    path = os.path.abspath(os.path.expanduser(str(filename)))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write(path, to_ase(structure), format=format or None)
    return path
