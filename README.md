# aiflow_nodes

Node library for pyiron/aiflow workflows.

## Layout

- `src/aiflow_nodes/` – the installable package
- `workflows/` – example and reference workflows (not part of the package)
- `tutorial/` – tutorial material (not part of the package)
- `tests/` – test suite

Node-specific documentation sits next to the code, e.g.
[VASP nodes](src/aiflow_nodes/atomistic/engine/vasp_new_overview.md) and
[VASP electrochemistry (CCE)](src/aiflow_nodes/electrochemistry/add_potential/CCE-electrode_overview.md).

## Changes

### Changed (breaking)

aiflow_nodes no longer carries copies of aiflow code; use aiflow's public API
instead.  Node hashes change, so results cached by the removed nodes are not
found again.

- `aiflow_nodes.executors` is removed.  Use the nodes of the same name in
  `aiflow.core.stdlib` (`ThreadPoolExecutor`, `ProcessPoolExecutor`,
  `ForkExecutor`, `SingleNodeExecutor`, `FluxClusterExecutor`,
  `SlurmExecutor`, `SlurmAdvancedSettings`).  `ThreadPoolExecutorNode` becomes
  `ThreadPoolExecutor`, `ProcessPoolExecutorNode` becomes
  `ProcessPoolExecutor`; `fcc_metals` is gone.
- `aiflow_nodes.utilities` is removed.  `Prepend`, `Append`, `GetItem` and the
  `ListOf…` nodes are in `aiflow.core.stdlib`; `Index` becomes `GetItem`, and
  `List5` becomes `ListOf`.
- From `aiflow_nodes.controls`, `branch`, `while_loop`, `loop_until`,
  `recursive`, `GetAttribute`, `Print` and `Or` are removed.  Use `Branch`,
  `WhileLoop`, `GetAttribute`, `Print` and `Or` from `aiflow.core.stdlib`.
  aiflow's `GetAttribute` raises `AttributeError` for a missing attribute
  instead of returning `None`.
- The old names whose ports did not change still work and give a
  `FutureWarning`: everything in `aiflow_nodes.executors` except `fcc_metals`,
  everything in `aiflow_nodes.utilities` except `Index` and `List5`, and
  `branch`, `GetAttribute`, `Print` and `Or` in `aiflow_nodes.controls`.  They
  are aiflow's nodes and behave like them: `ThreadPoolExecutorNode` and
  `ProcessPoolExecutorNode` default to 1 worker instead of 4, and `Or` returns
  one boolean, so it no longer combines array masks.
- `aiflow_nodes.databases.node_hash_db` is removed.  Its nodes are in
  `aiflow.database.nodes`, where `GetNode` returns an `aiflow.core.Graph`
  instead of a GUI graph.
- `iterate` and `IterToDataFrame` keep their signatures and run on aiflow's
  sweep (`aiflow.core.run_sweep`).  `IterToDataFrame` differs in a few edge
  cases:
  - it no longer prints anything for `debug=True`;
  - it rejects a template with an output called `error`, and a swept port
    called `error` gets the column `input_error`;
  - a template with one output that returns a one-element list or tuple gets
    that list in its column, where it used to be unpacked;
  - a dataclass returned on one of several outputs is spread into columns
    too, not only the single output's;
  - an empty `values` gives a DataFrame without columns.
- aiflow_nodes requires aiflow with the `store=` API (pyiron/aiflow#170).
  `Workflow.run()` returns `{node label: {output port: value}}` for every
  top-level node instead of the last node's output, and a workflow's store is
  `Workflow(name, store=…)` or `wf.run(store=…)` (an `aiflow.core.FileStore`
  or an `aiflow.database.PostgreSQLInstanceDatabase`) instead of `db=` or
  `storage_path=`.

## Development

Dependencies are managed with [pixi](https://pixi.sh) in `pyproject.toml`; the
environment is locked in `pixi.lock`.

```bash
pixi install          # default environment, with aiflow_nodes installed editable
pixi run test         # unit tests with coverage
pixi run lint         # ruff check + ruff format --check
pixi run deptry       # imports vs. declared dependencies
pixi run hooks        # all pre-commit hooks on all files (as CI does)
pixi run pre-commit install  # once per clone: lint on commit, tests on push
```

The tests on push run in the active environment, so push from a `pixi shell`
(here, or in the aiflow_env workspace when you develop aiflow too).

The hooks strip notebook outputs and reject binary files and files over
500 kB; see `.pre-commit-config.yaml`.

aiflow is not published yet. pixi installs it from the private
`pyiron/aiflow` repository at the commit pinned in
`[tool.pixi.pypi-dependencies]`, so git needs read access to that repository
(gh credential helper or SSH). To move to a newer aiflow, change `rev` and run
`pixi install`.

Without pixi, `pip install -e ".[all]"` works once aiflow is installed; some
dependencies (e.g. the LAMMPS binary) only come from conda-forge.

`[project]` in `pyproject.toml` declares the requirements: the core in
`dependencies`, each node family's stack in an extra (`lammps`, `vasp`,
`structure`, `thermodynamics`, `ml`, `assyst`, `gpaw`, `pyiron`, `database`,
`viz`). `[tool.pixi.package.run-dependencies]` is their conda side, with the
same bounds, plus what only conda-forge provides; exact versions live in
`pixi.lock`. From PyPI, the `lammps` and `gpaw` extras install the Python side
only; the LAMMPS and GPAW programs come from conda-forge or a local build.

To hide mechanical commits (file moves, renames) from `git blame`:

```bash
git config blame.ignoreRevsFile .git-blame-ignore-revs
```
