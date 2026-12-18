"""
WhileLoop examples: four loop patterns (no LAMMPS, no SLURM, nothing written)
=============================================================================
The body is always controls.Code (y = eval(code) of x); the conditions are the
general ProceedWhile*/ProceedUntilConverged nodes of controls_loops. Pull each
`*Loop` node and look at its outputs: `outputs` (body outputs of the last
iteration), `history` (one row per iteration), `n_iterations`, `stop_reason`.
The table of all WhileLoop ports is in while_loop_example.py.

1. HalveLoop: plain while. x -> x/2 while y > 1 (carry y -> x; the condition
   gets the current y as `value`).
   Expected: 6 iterations (y = 20, 10, 5, 2.5, 1.25, 0.625), "condition".
2. ScheduleLoop: a schedule with an early stop. y = x**2 for x = 1, 2, 3, 4, 5
   (`feed` into `feed_input` x), while y < threshold. The threshold (10) is
   wired from another node, an ordinary static input of the condition.
   Expected: 4 iterations (y = 1, 4, 9, 16), "condition"; `history` also has
   the fed x. Set the Threshold's x to 10 (threshold 101) and the schedule
   runs out first: 5 iterations, "schedule_end".
3. ConvergeLoop: history scope. x -> x/2 until |y_k - y_(k-1)| < 1e-3
   (ProceedUntilConverged gets the list of y so far).
   Expected: 10 iterations (y = 0.5**k), "condition".
4. CappedLoop: the iteration cap as a normal end. The HalveLoop body and
   condition, but max_iterations=3 and on_max="stop": the loop stops after 3
   iterations with stop_reason "max_iterations" (y = 5.0) instead of raising.

None of these carries with "auto": Code's output is y and its input x. A body
whose output and input share a name (e.g. a group with input `x` and output
`x`) needs only carry="auto".
"""

from aiflow.core import Workflow

from aiflow_nodes.controls import Code
from aiflow_nodes.controls_loops import (
    ProceedUntilConverged,
    ProceedWhileAbove,
    ProceedWhileBelow,
    WhileLoop,
)

wf = Workflow("while_loop_example_patterns")

# --- 1. plain while ---------------------------------------------------------
wf.HalveBody = Code(x=40.0, code="x/2")
wf.HalveCondition = ProceedWhileAbove(threshold=1.0)
wf.HalveLoop = WhileLoop(
    body=wf.HalveBody,
    condition=wf.HalveCondition,
    carry="y -> x",
    condition_map="y -> value",
)

# --- 2. schedule with early stop, wired threshold ---------------------------
wf.Threshold = Code(x=3.0, code="x**2 + 1")  # = 10, wired into the condition
wf.SquareBody = Code(x=0.0, code="x**2")
wf.SquareCondition = ProceedWhileBelow(threshold=wf.Threshold)
wf.ScheduleLoop = WhileLoop(
    body=wf.SquareBody,
    condition=wf.SquareCondition,
    feed="1, 2, 3, 4, 5",
    feed_input="x",
    condition_map="y -> value",
)

# --- 3. history scope -------------------------------------------------------
wf.ConvergeBody = Code(x=1.0, code="x*0.5")
wf.ConvergeCondition = ProceedUntilConverged(tol=1e-3, window=1)
wf.ConvergeLoop = WhileLoop(
    body=wf.ConvergeBody,
    condition=wf.ConvergeCondition,
    carry="y -> x",
    condition_map="y -> values",
    condition_scope="history",
)

# --- 4. iteration cap as a normal end ---------------------------------------
wf.CappedBody = Code(x=40.0, code="x/2")
wf.CappedCondition = ProceedWhileAbove(threshold=1.0)
wf.CappedLoop = WhileLoop(
    body=wf.CappedBody,
    condition=wf.CappedCondition,
    carry="y -> x",
    condition_map="y -> value",
    max_iterations=3,
    on_max="stop",
)
