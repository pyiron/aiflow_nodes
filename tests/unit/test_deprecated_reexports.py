"""Workflows written before nodes moved to aiflow.core.stdlib keep working."""

import importlib

import aiflow.core.stdlib as stdlib
import pytest
from aiflow.core import Workflow

MOVED = {
    "executors": {
        "FluxClusterExecutor": "FluxClusterExecutor",
        "ForkExecutor": "ForkExecutor",
        "ProcessPoolExecutor": "ProcessPoolExecutor",
        "ProcessPoolExecutorNode": "ProcessPoolExecutor",
        "SingleNodeExecutor": "SingleNodeExecutor",
        "SlurmAdvancedSettings": "SlurmAdvancedSettings",
        "SlurmExecutor": "SlurmExecutor",
        "ThreadPoolExecutor": "ThreadPoolExecutor",
        "ThreadPoolExecutorNode": "ThreadPoolExecutor",
    },
    "utilities": {
        "Append": "Append",
        "GetItem": "GetItem",
        "ListOf": "ListOf",
        "ListOfBooleans": "ListOfBooleans",
        "ListOfFloats": "ListOfFloats",
        "ListOfIntegers": "ListOfIntegers",
        "ListOfStrings": "ListOfStrings",
        "Prepend": "Prepend",
    },
    "controls": {
        "GetAttribute": "GetAttribute",
        "Or": "Or",
        "Print": "Print",
        "branch": "Branch",
    },
}


@pytest.mark.parametrize(
    ("module", "old", "new"),
    [(m, old, new) for m, names in MOVED.items() for old, new in names.items()],
)
def test_old_name_is_the_stdlib_node(module, old, new):
    namespace = {}
    exec(f"from aiflow_nodes.{module} import {old}", namespace)
    assert namespace[old] is getattr(stdlib, new)


@pytest.mark.parametrize("module", MOVED)
def test_unknown_name_raises(module):
    imported = importlib.import_module(f"aiflow_nodes.{module}")
    with pytest.raises(AttributeError, match="no attribute 'NoSuchNode'"):
        _ = imported.NoSuchNode


def test_old_import_runs_in_a_workflow():
    from aiflow_nodes.utilities import Append

    wf = Workflow("old")
    wf.appended = Append(xs=[1, 2], x=3)
    assert wf.run()["appended"] == {"list": [1, 2, 3]}
