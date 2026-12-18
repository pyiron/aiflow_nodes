"""
WhileLoop on SLURM: the two `submit` modes (tiny jobs, no LAMMPS)
=================================================================
Both loops halve x while y > 4: from x = 40, y = 20, 10, 5, 2.5, i.e.
4 iterations, stop_reason "condition", outputs {"y": 2.5}. The executor goes
into the loop's `executor_for_body`; `submit` says what is sent to SLURM:

1. EachIterationLoop: submit="each_iteration" (the default). Every body run is
   its own SLURM job (4 short jobs, one after the other); the condition and
   the carry run here in the GUI kernel. The log prints
   "WhileLoop: iteration k (body on executor_for_body)".
2. WholeLoopLoop: submit="whole_loop". The whole loop (body, condition, carry,
   all iterations) is ONE SLURM job; the GUI waits for it. The log prints
   "WhileLoop: the whole loop is submitted as one job".

Pulling a loop submits jobs. Check with `sacct -u $USER -S <today>`: loop 1
gives 4 jobs (job name while_each), loop 2 one job (while_whole).
The executors must be modal (non_modal False, the default). executorlib caches
results under the inputs, so pulling again replays them without new jobs (a
failed run too): after a change, set a fresh cache_directory. A relative
cache_directory is placed under aiflow's data storage, not next to this file.
Don't wire an executor into the WhileLoop's own `executor` port as well
(older route, same effect as "whole_loop").
"""

from aiflow.core import Workflow
from aiflow.core.stdlib import SlurmExecutor

from aiflow_nodes.controls import Code
from aiflow_nodes.controls_loops import ProceedWhileAbove, WhileLoop

QUEUES = "/cmmc/u/system/SLES12/soft/pyiron/dev/pyiron-resources-cmmc/queues"

wf = Workflow("while_loop_example_executor")

# --- 1. one job per iteration, decisions in the GUI -------------------------
wf.EachExecutor = SlurmExecutor(
    partition="s.cmmg",
    run_time_max=300,
    threads_per_core=1,
    pysqa_config_directory=QUEUES,
    cache_directory="./cache_while_example_each_1",
    job_name="while_each",
)
wf.EachBody = Code(x=40.0, code="x/2")
wf.EachCondition = ProceedWhileAbove(threshold=4.0)
wf.EachIterationLoop = WhileLoop(
    body=wf.EachBody,
    condition=wf.EachCondition,
    carry="y -> x",
    condition_map="y -> value",
    executor_for_body=wf.EachExecutor,
    submit="each_iteration",
)

# --- 2. the whole loop as one job -------------------------------------------
wf.WholeExecutor = SlurmExecutor(
    partition="s.cmmg",
    run_time_max=300,
    threads_per_core=1,
    pysqa_config_directory=QUEUES,
    cache_directory="./cache_while_example_whole_1",
    job_name="while_whole",
)
wf.WholeBody = Code(x=40.0, code="x/2")
wf.WholeCondition = ProceedWhileAbove(threshold=4.0)
wf.WholeLoopLoop = WhileLoop(
    body=wf.WholeBody,
    condition=wf.WholeCondition,
    carry="y -> x",
    condition_map="y -> value",
    executor_for_body=wf.WholeExecutor,
    submit="whole_loop",
)
