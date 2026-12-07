"""The stored agentic benchmark run with the real agent on Slurm.

The same canvas as ``workflow_agent_benchmark_stored.py``, set up for a real
measurement: every cell is one Slurm job on ``s.cmmg`` and runs the real agent
(``synthetic=False``), which **spends money**: tasks x repeats generation turns
per arm.  Here it is the first two ``atomistic_hard`` tasks, twice each.  See
``workflow_agent_benchmark_stored.py`` for what the nodes do and how a second
run restores every cell from the database.
"""

from aiflow.core import Workflow
from aiflow_evals.nodes import (
    BenchCell,
    BenchmarkReport,
    CheckRecords,
    CompareArms,
    ExpandOutcomes,
    RepeatTasks,
    SelectTasks,
)
from aiflow_evals.sweeps import IterToDataFrame

from aiflow_nodes.executors import SlurmExecutor

wf = Workflow("workflow_agent_benchmark_slurm")
wf.storage_enabled = True

wf.SlurmExecutor = SlurmExecutor(
    partition="s.cmmg",
    run_time_max=3600,
    pysqa_config_directory="/cmmc/u/system/SLES12/soft/pyiron/dev/pyiron-resources-cmmc/queues",
    cache_directory="/u/neugebau/cache_slurm",
)

wf.cell = BenchCell(synthetic=False, store=True)

wf.tasks = SelectTasks(source="atomistic_hard", task_indices="0-1")

wf.cells = RepeatTasks(tasks=wf.tasks, repeats=2)

wf.sweep = IterToDataFrame(
    node=wf.cell,
    input_label="task,rep,arm",
    values=wf.cells,
    debug=False,
    executor=wf.SlurmExecutor,
    store=True,
)

wf.checked = CheckRecords(df=wf.sweep)

wf.results = ExpandOutcomes(df=wf.sweep)

wf.report = BenchmarkReport(df=wf.results)

wf.comparison = CompareArms(df=wf.results)
