"""One node to choose the machine-learning potential that a workflow uses."""

from typing import Literal

from aiflow.core import as_function_node


@as_function_node("engine")
def MLIPEngine(
    model: Literal[
        "GRACE-FS-OAM",
        "GRACE-1L-OAM",
        "GRACE-2L-OAM",
        "GRACE-FS-OMAT",
        "GRACE-1L-OMAT",
        "GRACE-2L-OMAT",
        "ACE",
    ] = "GRACE-FS-OAM",
    ace_potential_file: str | None = None,
):
    """Engine for a GRACE foundation model or for an ACE potential file.

    Wire the output wherever a workflow takes an ``engine`` and change `model`
    to switch the potential; nothing else in the workflow has to change.

    Args:
        model (str): a GRACE foundation model, or ``"ACE"`` to read the potential
            from `ace_potential_file`
        ace_potential_file (str): path to a ``.yace`` or ``.yaml`` ACE potential
            (``~`` is expanded; a relative path is taken from the working
            directory); required for ``model="ACE"``, ignored otherwise
    Returns:
        the engine holding the calculator
    """
    from pathlib import Path

    from aiflow_nodes.atomistic.engine.ase import GRACE, Ace

    if model == "ACE":
        if not ace_potential_file:
            raise ValueError('model="ACE" needs ace_potential_file.')
        path = Path(ace_potential_file).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"ACE potential file not found: {path.resolve()} "
                "(a relative path is taken from the working directory)."
            )
        return Ace(potential_file=str(path)).pull()
    return GRACE(model=model).pull()
