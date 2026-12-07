"""
Agentic workflow-generation benchmark — a task's record in the database
=======================================================================
``WorkflowAgent`` returns each task's whole output as one JSON record: the
measured ``BenchOutcome`` fields *and* the text of every file the run left in
its task directory.  With the reserved ``store`` port on, the record lives in
aiflow's database, so a result stays explainable after the task directory is
gone.  This workflow runs and checks that.

The switch
----------
``cell.synthetic`` chooses what a cell runs:

``True`` (default) — free
    ``SyntheticTask`` writes a small task directory and returns a record as the
    agent does, but calls no model.  Use it to see the machinery work.

``False`` — spends money
    The real agent (``RunSingleBenchmark``): one generation turn per task costs
    real money.  Start with one task, and set ``model`` and ``max_repairs`` on
    the same node.

Tasks
-----
``tasks.source`` picks the set: a curated tier (``generic``, ``aiflow_nodes``,
``atomistic``, ``atomistic_hard``), ``all`` of them, or ``custom`` for the tasks
typed into ``task_1`` … ``task_5``.  ``task_indices`` (``"0,3"``, ``"1-2"``) and
``limit`` narrow it, so one hard task can be run without editing a list.  The
default is two free custom tasks.  The hard tiers are range-checked and
long-running; with the real agent they are the expensive choice.

Repetitions
-----------
``cells.repeats`` is the number of runs per task.  An LLM does not answer the
same way twice; the spread over repetitions is the noise a difference between
models or arms has to beat.  Each repetition has its own ``rep_NNN/`` directory
and its own stored row.  With the real agent the cost is tasks × repeats runs per
arm.

Arms
----
``cells.arms`` is ``aiflow``, ``scratch`` or ``both``.  ``aiflow`` composes a
workflow from the node library; ``scratch`` writes plain Python with the
framework forbidden, and is the control.  ``both`` runs every task and
repetition in each arm with the same settings, so the difference between them is
the framework; it doubles the number of runs.

How it is wired
---------------
1. ``SelectTasks`` chooses the tasks, ``RepeatTasks`` turns them into
   ``(task, rep, arm)`` cells, and ``BenchCell`` is the sweep template, with ``store`` switched on by
   ``set_reserved_port``: that stores **every cell** as its own row, linked to
   the sweep.
2. ``IterToDataFrame`` runs it over the cells.  Its frame has the swept ``task``,
   ``rep`` and ``arm`` columns and one ``result`` column: the records.
3. ``ExpandOutcomes`` turns that into the usual table, one column per
   ``BenchOutcome`` field — what ``BenchmarkReport`` and ``PlotBenchmark`` read.
4. ``CompareArms`` reports the noise: for every task and arm the pass rate,
   repairs and cost with their spread over the repetitions, and per arm the
   pass rate with a confidence interval and the number of unstable tasks (those
   that pass in some runs and fail in others).  ``BenchmarkReport`` pools the
   runs; this is the view that separates a real difference from chance.
5. ``CheckRecords`` is the test.  For every record it checks that the outcome
   parses, that the artifacts are there, and that ``restore_artifacts`` rebuilds
   them byte for byte in a fresh directory.  It raises if one does not, so a
   broken record fails the run.

What to do with it
------------------
Run it, then run it again.  The second run restores every cell from the
database instead of executing the template: ``started_utc`` in the checked
table is unchanged, and so is the record.  Delete the task directories between
the runs (``workdir``) and the check still passes, because it reads the
artifacts from the record, not from disk.

Cells of a sweep are stored only when the run has a database: the one the GUI
is connected to, or ``wf.db = ...`` in a script.  Without one the sweep still
runs and the check still passes, but nothing is restored on the second run.
``wf.storage_enabled = False`` turns the recording off.  A cell that failed in
the harness is stored like any other; to measure it again, delete its row or
switch ``store`` off.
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

wf = Workflow("workflow_agent_benchmark_stored")
wf.storage_enabled = True

wf.SlurmExecutor = SlurmExecutor(
    partition="s.cmmg",
    run_time_max=3600,
    pysqa_config_directory="/cmmc/u/system/SLES12/soft/pyiron/dev/pyiron-resources-cmmc/queues",
    cache_directory="/u/neugebau/cache_slurm",
)

wf.cell = BenchCell(synthetic=False, store=True)

wf.tasks = SelectTasks(
    source="atomistic_hard",
    task_indices="0-1",
    task_1="Sample sin(x) at 50 points between 0 and 2*pi and plot it.",
    task_2="Create an array of the integers from 1 to 20 and print their sum.",
)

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
