"""Integration tests run real LAMMPS.

They are marked ``slow``, so the pre-push hook leaves them to CI, and they are
skipped where LAMMPS is not installed: without it they would error in their
fixtures (or, for a test that expects ``run_lammps`` to fail, pass for the wrong
reason).  LAMMPS is found as the nodes find it: ``ASE_LAMMPSRUN_COMMAND``, else
``lmp_mpi`` (the engine's default) or ``lmp``.
"""

import os
import pathlib
import shutil

import pytest

_HERE = pathlib.Path(__file__).parent


def _lammps_available() -> bool:
    return bool(
        os.environ.get("ASE_LAMMPSRUN_COMMAND")
        or shutil.which("lmp_mpi")
        or shutil.which("lmp")
    )


def pytest_collection_modifyitems(config, items):
    skip = pytest.mark.skip(
        reason="needs LAMMPS (set ASE_LAMMPSRUN_COMMAND or put lmp_mpi on PATH)"
    )
    for item in items:
        if _HERE not in pathlib.Path(item.fspath).parents:
            continue
        item.add_marker(pytest.mark.slow)
        if not _lammps_available():
            item.add_marker(skip)
