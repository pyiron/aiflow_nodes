"""Nodes specific to the CMMC cluster (staging module).

``CMMC_SlurmExecutor`` is aiflow's ``SlurmExecutor`` with the cluster's details
filled in: the pysqa queue directory, the queues and their limits, and how many
MPI ranks fit on a physical core.  The batch scripts themselves are still read
from the shared queue directory, so changes made there are picked up.
"""

import os
from typing import Literal

from aiflow.core import as_function_node

CMMC_QUEUE_DIRECTORY = (
    "/cmmc/u/system/SLES12/soft/pyiron/dev/pyiron-resources-cmmc/queues"
)

#: The queues of ``queue.yaml`` (s_cmmg and p_cmmg are left out: the cmmg script
#: picks the partition itself).  Below ``cores_per_node`` cores a job shares a
#: node (``shared``), from there on it gets whole nodes (``exclusive``).
CMMC_QUEUES = {
    "cmmg": {
        "script": "cmmg.sh",
        "cores_min": 1,
        "cores_max": 2560,
        "run_time_max": 345600,
        "cores_per_node": 256,
        "threads_per_physical_core": 2,
        "shared": "s.cmmg",
        "exclusive": "p.cmmg",
    },
    "cmti": {
        "script": "cmti.sh",
        "cores_min": 1,
        "cores_max": 1200,
        "run_time_max": 345600,
        "cores_per_node": 40,
        "threads_per_physical_core": 1,
        "shared": "s.cmfe",
        "exclusive": "p.cmfe",
    },
    "cmti_large": {
        "script": "cmti_large.sh",
        "cores_min": 40,
        "cores_max": 1200,
        "run_time_max": 345600,
        "cores_per_node": 40,
        "threads_per_physical_core": 1,
        "shared": "s.cmfe",
        "exclusive": "p.cmfe",
    },
}


def cmmc_resources(queue: str, cores: int, hyperthreading: bool = True) -> dict:
    """What *cores* physical cores on *queue* amount to.

    Returns ``ranks`` (MPI ranks), ``tasks_per_core``, ``partition`` (the SLURM
    partition), ``nodes`` and ``exclusive``.  Raises for an unknown queue or a
    core count outside the queue's limits.
    """
    if queue not in CMMC_QUEUES:
        raise ValueError(f"queue must be one of {list(CMMC_QUEUES)}, got {queue!r}")
    q = CMMC_QUEUES[queue]
    cores = int(cores)
    if not q["cores_min"] <= cores <= q["cores_max"]:
        raise ValueError(
            f"{queue} takes {q['cores_min']} to {q['cores_max']} cores, got {cores}"
        )
    tasks_per_core = q["threads_per_physical_core"] if hyperthreading else 1
    exclusive = cores >= q["cores_per_node"]
    return {
        "ranks": cores * tasks_per_core,
        "tasks_per_core": tasks_per_core,
        "partition": q["exclusive"] if exclusive else q["shared"],
        "nodes": -(-cores // q["cores_per_node"]),
        "exclusive": exclusive,
    }


def _hyperthreading_template(script: str, tasks_per_core: int) -> str:
    """The site's batch *script* with *tasks_per_core* ranks on each core.

    pysqa renders the script with ``cores`` = the number of ranks.  Only
    ``--ntasks`` should see that number; the script also picks the partition and
    the node count from ``cores``, which has to be the physical cores there
    (256 ranks on 128 cores fit on a shared node).
    """
    ntasks = "#SBATCH --ntasks={{cores}}"
    hint = "#SBATCH --hint=nomultithread"
    lines = [line.rstrip() for line in script.splitlines()]
    if lines.count(ntasks) != 1 or lines.count(hint) != 1:
        raise ValueError(
            f"the batch script must have one line '{ntasks}' and one line '{hint}' "
            "for hyperthreading; has the cluster's script changed?"
        )
    lines[lines.index(ntasks)] = "#SBATCH --ntasks={{ranks}}"
    lines[lines.index(hint)] = f"#SBATCH --ntasks-per-core={tasks_per_core}"
    return (
        "{% set ranks = cores %}"
        f"{{% set cores = ranks // {tasks_per_core} %}}" + "\n".join(lines) + "\n"
    )


@as_function_node("Executor")
def CMMC_SlurmExecutor(
    queue: Literal["cmmg", "cmti", "cmti_large"] = "cmmg",
    cores: int = 64,
    hyperthreading: bool = True,
    run_time_max: int = 3600,  # in seconds
    memory_max: int | None = None,  # in GB
    job_name: str = "",
    cache_directory: str = "./cache",
    non_modal: bool = False,
):
    """Run nodes as SLURM jobs on the CMMC cluster.

    ``queue`` and what it gives:

    - ``cmmg``: 256 cores per node, 2 hardware threads per core, up to 2560
      cores (s.cmmg below 256 cores, p.cmmg from 256);
    - ``cmti``: 40 cores per node, 1 thread per core, up to 1200 cores (s.cmfe
      below 40 cores, p.cmfe from 40);
    - ``cmti_large``: as cmti, from 40 cores, with the ``longrun`` QOS.  Its
      script always asks for 29 days, whatever ``run_time_max`` says.

    From a full node on (256 or 40 cores) the job gets whole nodes, so use
    multiples of that.

    ``cores`` is the number of physical cores.  With ``hyperthreading`` the job
    runs one MPI rank per hardware thread: 64 cores on cmmg run 128 ranks at the
    same billing (W/MEAM LAMMPS benchmark, 2026-11-27: 1.57x faster than 64
    ranks).  It changes nothing on cmti, which has one thread per core.  The run
    nodes take their rank count from this executor.  Switch it off for codes
    that don't gain from it.

    ``run_time_max`` is in seconds, at most 345600 (4 days).  ``memory_max`` is
    in GB per node; None uses the queue's default.  ``non_modal`` submits and
    doesn't wait (see ``SlurmExecutor``, which also has the settings left out
    here).
    """
    from aiflow.core.stdlib import SlurmAdvancedSettings, SlurmExecutor

    resources = cmmc_resources(queue, cores, hyperthreading)
    limit = CMMC_QUEUES[queue]["run_time_max"]
    if not 0 < int(run_time_max) <= limit:
        raise ValueError(
            f"{queue} takes a run_time_max of 1 to {limit} s, got {run_time_max}"
        )
    per_node = CMMC_QUEUES[queue]["cores_per_node"]
    if resources["exclusive"] and int(cores) % per_node:
        print(
            f"CMMC_SlurmExecutor: {cores} cores book {resources['nodes']} whole "
            f"{queue} nodes ({resources['nodes'] * per_node} cores)"
        )

    settings = {
        "partition": queue,
        "pysqa_config_directory": CMMC_QUEUE_DIRECTORY,
    }
    if resources["tasks_per_core"] > 1:
        # pysqa always uses the queue's own script, so the changed script goes
        # to SLURM directly, without the pysqa directory.
        script = os.path.join(CMMC_QUEUE_DIRECTORY, CMMC_QUEUES[queue]["script"])
        with open(script) as f:
            template = _hyperthreading_template(f.read(), resources["tasks_per_core"])
        settings = {
            "partition": resources["partition"],
            "advanced": SlurmAdvancedSettings._original_dataclass(
                submission_template=template
            ),
        }
    executor = SlurmExecutor._original_func(
        run_time_max=int(run_time_max),
        memory_max=memory_max,
        threads_per_core=resources["ranks"],
        cache_directory=cache_directory,
        job_name=job_name,
        non_modal=non_modal,
        **settings,
    )
    return executor
