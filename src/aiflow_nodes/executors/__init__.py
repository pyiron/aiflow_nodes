"""Deprecated: the executor nodes are in :mod:`aiflow.core.stdlib`.

A package, so that aiflow's node tree does not list it as an empty module.
"""

from aiflow_nodes._deprecated import stdlib_reexports

__getattr__ = stdlib_reexports(
    __name__,
    {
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
)
