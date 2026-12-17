"""Deprecated names of nodes that moved to :mod:`aiflow.core.stdlib`."""

from collections.abc import Callable

import aiflow.core.stdlib


def stdlib_reexports(module: str, moved: dict[str, str]) -> Callable:
    """A module ``__getattr__`` that serves *moved* names from aiflow's stdlib.

    *moved* maps the old name in *module* to the name in ``aiflow.core.stdlib``.
    The node is aiflow's own class, so a workflow saved again refers to its new
    path.
    """

    def __getattr__(name: str):
        if name not in moved:
            raise AttributeError(f"module {module!r} has no attribute {name!r}")
        return getattr(aiflow.core.stdlib, moved[name])

    return __getattr__
