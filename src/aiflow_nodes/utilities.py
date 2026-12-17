"""Deprecated: the list nodes are in :mod:`aiflow.core.stdlib`."""

from aiflow_nodes._deprecated import stdlib_reexports

__getattr__ = stdlib_reexports(
    __name__,
    {
        "Append": "Append",
        "GetItem": "GetItem",
        "ListOf": "ListOf",
        "ListOfBooleans": "ListOfBooleans",
        "ListOfFloats": "ListOfFloats",
        "ListOfIntegers": "ListOfIntegers",
        "ListOfStrings": "ListOfStrings",
        "Prepend": "Prepend",
    },
)
