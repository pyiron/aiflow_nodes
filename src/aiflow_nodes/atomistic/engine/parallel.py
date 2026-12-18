"""Parallel launch commands for the engine run nodes (staging module).

Used by `RunLammpsBase` and `RunLammpsCalculation`; meant for the other run
nodes too (e.g. `RunVaspCalculation`, not wired yet). The run nodes
get the number of MPI ranks as `threads_per_core`: an executor injects its own
`threads_per_core` (the job's slot count) into that port (aiflow
`FunctionNode.execute`). The user's command only says *what* to run; the rank
count is always put in here, from `threads_per_core`:

- empty command: the node's default (e.g. `mpiexec -n N --oversubscribe lmp_mpi`)
  plus its arguments (`-in lmp.in`);
- a binary (`lmp_mpi`, `/path/lmp_brunner_mpi`, `vasp_std`): the node's
  launcher in front (`mpiexec -n N [--oversubscribe]`), its arguments after;
- a pyiron run script (`.../run_lammps_<version>.sh`, optionally after
  `bash`/`sh`): `<script> N`, as the pyiron scripts take `$1` = ranks, and
  `PYIRON_CORES=N` in the environment, which the newer scripts read first
  (`CORES=${PYIRON_CORES:=$1}`). The script picks its own input file, so no
  arguments are added;
- a command that already has a launcher (`mpiexec`/`mpirun`/`srun`, also after
  `module load ... &&`): the count after `-n`/`-np`/`--np`/`--ntasks` is set to
  N, or `-n N` is inserted after the launcher.

A count already written in the command (`script.sh 32`, `mpiexec -n 4 ...`) is
replaced by N, with a note. N = 1 is the port default, i.e. "not set" without an
executor, so it never lowers a larger count written in the command (a local run
of `script.sh 32` keeps 32 ranks).
"""

from __future__ import annotations

import re

_LAUNCHER = re.compile(r"(?:^|(?<=\s))(?:\S*/)?(?:mpiexec|mpirun|srun)(?=\s|$)")
_SHELLS = ("bash", "sh")
_COUNT = re.compile(
    r"(?<=\s)(?P<flag>-n|-np|--np|--ntasks)(?P<sep>\s+|=)(?P<count>\d+)\b"
)
_SEPARATOR = re.compile(r"(&&|;)")


def _ranks(n) -> int:
    try:
        n = int(n)
    except (TypeError, ValueError):
        return 1
    return max(n, 1)


def _choose(written: int, n: int, what: str, notes: list[str]) -> int:
    """The rank count to use when `written` is already in the command."""
    if written == n:
        return n
    if n == 1:
        notes.append(
            f"{what} asks for {written} ranks; threads_per_core is 1 (not set), "
            f"so the {written} is kept"
        )
        return written
    notes.append(f"{what} asked for {written} ranks; using threads_per_core = {n}")
    return n


def _last_segment(command: str) -> tuple[str, str]:
    """('module load vasp && ', 'vasp_std'): the part before the last `&&`/`;`
    and the last command itself."""
    parts = _SEPARATOR.split(command)
    if len(parts) == 1:
        return "", command.strip()
    head = "".join(parts[:-1])
    return head.rstrip() + " ", parts[-1].strip()


def _has_args(command: str, args: str) -> bool:
    """True if the first word of `args` (e.g. '-in') is already in `command`."""
    words = args.split()
    return not words or words[0] in command.split()


def _with_args(command: str, args: str) -> str:
    return command if _has_args(command, args) else f"{command} {args}"


def parallel_command(
    command: str | None,
    n,
    default: str,
    args: str = "",
    launcher: str = "mpiexec -n {n}",
    what: str = "the command",
) -> tuple[str, dict[str, str], list[str]]:
    """The shell command that runs `command` on `n` MPI ranks.

    Parameters
    ----------
    command
        What to run: None/"" for `default`, a binary, a pyiron run script, or a
        full command with a launcher (see the module docstring).
    n
        The number of ranks, the node's `threads_per_core` (None/0 count as 1).
    default
        The node's default command, with `{n}` for the rank count, e.g.
        "mpiexec -n {n} --oversubscribe lmp_mpi".
    args
        Arguments after a binary or a launcher command, e.g. "-in lmp.in";
        added only when their first word is not in the command yet, and never
        to a run script.
    launcher
        Put in front of a bare binary, with `{n}`.
    what
        Name of the command in the notes, e.g. "lmp_command".

    Returns
    -------
    (command, env, notes)
        The command to run, environment variables to add (`PYIRON_CORES` for
        a run script), and notes for the node to print.
    """
    n = _ranks(n)
    notes: list[str] = []
    command = (command or "").strip()
    if not command:
        return _with_args(default.format(n=n), args), {}, notes

    head, last = _last_segment(command)
    words = last.split()

    # a launcher already in the command: set its count
    found = _LAUNCHER.search(last)
    if found:
        before, body = last[: found.end()], last[found.end() :]
        match = _COUNT.search(body)
        if match:
            use = _choose(int(match["count"]), n, what, notes)
            body = body[: match.start("count")] + str(use) + body[match.end("count") :]
        else:
            body = f" -n {n}" + body
        return _with_args(head + before + body, args), {}, notes

    # a pyiron run script: <script> N, plus PYIRON_CORES
    i = 1 if words and words[0] in _SHELLS and len(words) > 1 else 0
    if words and words[i].endswith(".sh"):
        rest = words[i + 1 :]
        if rest and rest[0].isdigit():
            use = _choose(int(rest[0]), n, what, notes)
            rest = rest[1:]
        else:
            use = n
        words = words[: i + 1] + [str(use)] + rest
        return head + " ".join(words), {"PYIRON_CORES": str(use)}, notes

    # a bare binary: launcher in front
    return _with_args(head + f"{launcher.format(n=n)} {last}", args), {}, notes


def ranks_used(command: str | None, n) -> int:
    """The rank count `parallel_command` runs `command` with for
    threads_per_core = `n` (e.g. for recording what a run used)."""
    cmd, env, _ = parallel_command(command, n, default="mpiexec -n {n} _")
    if "PYIRON_CORES" in env:
        return int(env["PYIRON_CORES"])
    _, last = _last_segment(cmd)
    found = _LAUNCHER.search(last)
    match = _COUNT.search(last[found.end() :]) if found else None
    return int(match["count"]) if match else _ranks(n)
