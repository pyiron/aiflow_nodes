"""
WhileLoop example, step 2: connected
====================================
Newton's method for sqrt(2): start at x = 1 and repeat x -> (x + 2/x) / 2
until the value stops changing. No LAMMPS, no SLURM, nothing written to disk.
The same three nodes as while_loop_example_unwired.py, now connected.

How the loop runs, per iteration:
  1. run `Body` (connected to the loop's `body`) with its current inputs
  2. condition_map "y -> values" with condition_scope "history": `Condition`
     gets the list of all y so far as `values`, and returns `proceed`
  3. proceed False -> stop; otherwise carry "y -> x" (the body's output y
     becomes its input x) and go to 1 (at most max_iterations times)

Pull `NewtonLoop` and look at its outputs:
  outputs       the body's outputs of the last iteration: {"y": 1.414213562373095}
  history       one row per iteration (iteration, y)
  n_iterations  6
  stop_reason   "condition"  (others: "schedule_end" when a `feed` schedule
                runs out, "max_iterations" when on_max="stop")

Try: set the body's x to 100 (more iterations), or tol to 1e-3 (fewer).

All WhileLoop ports (aiflow_nodes.controls_loops), and whether this example
uses them:
  body               the node run once per iteration (a function or group node)   used
  condition          node returning `proceed` (bool), run after each iteration    used
  carry              "out -> in, ...": body outputs into body inputs for the      used
                     next iteration. "auto" carries every output that has the
                     name of an input ("auto, a -> b" adds renames); here Code's
                     output y and input x differ, so the pair is needed
  feed, feed_input   a schedule ("1.7, 1.8, 1.9", a list or an array) written     no
                     into the body input `feed_input`, one value per iteration;
                     the loop ends ("schedule_end") when it runs out
  record             body outputs kept in `history` (None: all)                   no
  condition_map      "body_name -> condition_input"; same names need no entry     used
  condition_sees     "outputs" or "inputs+outputs" (also the body's inputs)       no
  condition_scope    "last" (current value) or "history" (list so far)            used
  max_iterations     the cap                                                      used
  on_max             at the cap: "raise" (default) or "stop"                      no
  executor_for_body  an executor (e.g. SlurmExecutor) for the body runs           no
  submit             with executor_for_body: "each_iteration" (one job per body   no
                     run, the condition here) or "whole_loop" (all iterations
                     in one job)
A condition input called `iteration` or `history` also gets the number of
iterations done or the history table so far.

More examples: while_loop_example_patterns.py (plain while, schedule, history,
iteration cap), while_loop_example_executor.py (the two `submit` modes on SLURM).
"""

from aiflow.core import Workflow

from aiflow_nodes.controls import Code
from aiflow_nodes.controls_loops import ProceedUntilConverged, WhileLoop

wf = Workflow("while_loop_example")

# The body: one Newton step for sqrt(2).  y = (x + 2/x) / 2
wf.Body = Code(x=1.0, code="(x + 2/x) / 2")

# The condition: proceed until the last change in y is below tol.
wf.Condition = ProceedUntilConverged(tol=1e-12, window=1)

# The loop: body and condition connected, y carried back into x.
wf.NewtonLoop = WhileLoop(
    body=wf.Body,
    condition=wf.Condition,
    carry="y -> x",
    condition_map="y -> values",
    condition_scope="history",
    max_iterations=20,
)
