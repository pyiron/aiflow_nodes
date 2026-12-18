"""
WhileLoop example, step 1: the pieces, not yet connected
=========================================================
Newton's method for sqrt(2): start at x = 1 and repeat x -> (x + 2/x) / 2
until the value stops changing. No LAMMPS, no SLURM, nothing written to disk.

The three nodes are on the canvas, but nothing is connected and the loop's
settings are empty, so the loop does not run yet (it raises "nothing would
stop it"). To make it work in the GUI (the result is while_loop_example.py,
which also has the table of all WhileLoop ports):

1. Connect `Body` (its node handle) to the loop's `body` input. The loop runs
   this node once per iteration.
2. Connect `Condition` to the loop's `condition` input. After each iteration
   the loop runs it; it returns `proceed` (True = run another iteration).
3. Type the settings into the loop:
   - carry            = "y -> x"       the body's output y becomes its input x
                                        for the next iteration (without it,
                                        every iteration would start from x = 1).
                                        "auto" doesn't work here: Code's output
                                        is y, its input x, so no names match
   - condition_map    = "y -> values"  the condition's `values` input receives y
   - condition_scope  = "history"      ... as the list of y so far, not just the
                                        last value (ProceedUntilConverged
                                        compares the last two)
4. Pull `NewtonLoop`. Expected: 6 iterations, stop_reason "condition",
   outputs {"y": 1.414213562373095}; `history` has one row per iteration.

`max_iterations` (20) is the safety net: had the condition never stopped the
loop, it would raise after 20 iterations (or stop, with on_max="stop").

More examples: while_loop_example_patterns.py (plain while, schedule, history,
iteration cap), while_loop_example_executor.py (SLURM: one job per iteration,
or the whole loop as one job).
"""

from aiflow.core import Workflow

from aiflow_nodes.controls import Code
from aiflow_nodes.controls_loops import ProceedUntilConverged, WhileLoop

wf = Workflow("while_loop_example_unwired")

# The body: one Newton step for sqrt(2).  y = (x + 2/x) / 2
wf.Body = Code(x=1.0, code="(x + 2/x) / 2")

# The condition: proceed until the last change in y is below tol.
wf.Condition = ProceedUntilConverged(tol=1e-12, window=1)

# The loop: not connected yet, settings empty.  body=None only marks the
# input as empty: left out, aiflow would look for a node called "NotData".
wf.NewtonLoop = WhileLoop(body=None, max_iterations=20)
