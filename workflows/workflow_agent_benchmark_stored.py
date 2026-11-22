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

Repetitions
-----------
``cells.repeats`` is the number of runs per task.  An LLM does not answer the
same way twice; the spread over repetitions is the noise a difference between
models or arms has to beat.  Each repetition has its own ``rep_NNN/`` directory
and its own stored row.  With the real agent the cost is tasks × repeats runs.

How it is wired
---------------
1. ``RepeatTasks`` turns the tasks into ``(task, rep)`` cells, and ``BenchCell``
   is the sweep template, with ``store`` switched on by
   ``set_reserved_port``: that stores **every cell** as its own row, linked to
   the sweep.
2. ``IterToDataFrame`` runs it over the cells.  Its frame has the swept ``task``
   and ``rep`` columns and one ``result`` column: the records.
3. ``ExpandOutcomes`` turns that into the usual table, one column per
   ``BenchOutcome`` field — what ``BenchmarkReport`` and ``PlotBenchmark`` read.
4. ``CheckRecords`` is the test.  For every record it checks that the outcome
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
from aiflow.core.node import set_reserved_port
from aiflow_evals.nodes import (
    BenchCell,
    BenchmarkReport,
    CheckRecords,
    ExpandOutcomes,
    RepeatTasks,
    TaskList,
)
from aiflow_evals.sweeps import IterToDataFrame

wf = Workflow("workflow_agent_benchmark_stored")
wf.storage_enabled = True

wf.tasks = TaskList(
    task_1="Sample sin(x) at 50 points between 0 and 2*pi and plot it.",
    task_2="Create an array of the integers from 1 to 20 and print their sum.",
)

wf.cells = RepeatTasks(tasks=wf.tasks, repeats=3)  # runs per task

wf.cell = BenchCell(synthetic=True)  # False runs the real agent and costs money
set_reserved_port(wf.cell, "store", True)  # store every cell of the sweep

wf.sweep = IterToDataFrame(node=wf.cell, input_label="task,rep", values=wf.cells)

wf.checked = CheckRecords(df=wf.sweep)

wf.results = ExpandOutcomes(df=wf.sweep)

wf.report = BenchmarkReport(df=wf.results)


if __name__ == "__main__":
    wf.run()
