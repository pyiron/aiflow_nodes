"""parallel_command (atomistic/engine/parallel.py) and its use in the LAMMPS run
nodes: the MPI rank count always comes from threads_per_core (injected by an
executor), whatever lmp_command says."""

import subprocess
import types

import pytest
from ase.build import bulk

from aiflow_nodes.atomistic.engine import lammps
from aiflow_nodes.atomistic.engine.parallel import parallel_command, ranks_used

LMP = {
    "default": "mpiexec -n {n} --oversubscribe lmp_mpi",
    "args": "-in lmp.in",
    "launcher": "mpiexec -n {n} --oversubscribe",
    "what": "lmp_command",
}
BRUNNER = "/cmmc/u/x/lammps/bin/run_lammps_2024.08.29_brunner.sh"


def run(command, n, **kw):
    return parallel_command(command, n, **{**LMP, **kw})


# ---- default and bare binaries --------------------------------------------
@pytest.mark.parametrize("command", [None, "", "   "])
def test_default_command(command):
    cmd, env, notes = run(command, 4)
    assert cmd == "mpiexec -n 4 --oversubscribe lmp_mpi -in lmp.in"
    assert env == {} and notes == []


@pytest.mark.parametrize("n", [None, 0, "x"])
def test_unset_ranks_count_as_one(n):
    assert run(None, n)[0] == "mpiexec -n 1 --oversubscribe lmp_mpi -in lmp.in"


def test_binary_gets_launcher_and_input():
    cmd, env, notes = run("/opt/lammps/lmp_brunner_mpi", 32)
    assert cmd == "mpiexec -n 32 --oversubscribe /opt/lammps/lmp_brunner_mpi -in lmp.in"
    assert env == {} and notes == []


def test_binary_with_own_input_is_not_given_a_second_one():
    cmd, _, _ = run("lmp_mpi -in other.in", 8)
    assert cmd == "mpiexec -n 8 --oversubscribe lmp_mpi -in other.in"


def test_binary_after_module_load():
    cmd, _, _ = run("module load lammps && lmp", 4)
    assert cmd == "module load lammps && mpiexec -n 4 --oversubscribe lmp -in lmp.in"


# ---- pyiron run scripts -----------------------------------------------------
def test_script_gets_ranks_and_pyiron_cores():
    cmd, env, notes = run(BRUNNER, 64)
    assert cmd == f"{BRUNNER} 64"
    assert env == {"PYIRON_CORES": "64"}
    assert notes == []


def test_script_written_count_is_replaced_with_a_note():
    cmd, env, notes = run(f"{BRUNNER} 32", 64)
    assert cmd == f"{BRUNNER} 64"
    assert env == {"PYIRON_CORES": "64"}
    assert len(notes) == 1 and "32" in notes[0] and "64" in notes[0]


def test_script_written_count_kept_when_threads_per_core_is_one():
    cmd, env, notes = run(f"{BRUNNER} 32", 1)
    assert cmd == f"{BRUNNER} 32"
    assert env == {"PYIRON_CORES": "32"}
    assert len(notes) == 1 and "kept" in notes[0]


def test_script_same_count_no_note():
    assert run(f"{BRUNNER} 32", 32) == (f"{BRUNNER} 32", {"PYIRON_CORES": "32"}, [])


def test_script_after_bash_keeps_extra_arguments():
    cmd, env, _ = run("bash run.sh 4 2", 16)
    assert cmd == "bash run.sh 16 2"
    assert env == {"PYIRON_CORES": "16"}


def test_script_gets_no_input_argument():
    assert "-in" not in run(BRUNNER, 4)[0]


# ---- commands that already have a launcher ----------------------------------
@pytest.mark.parametrize(
    "command, n, expected",
    [
        ("mpiexec -n 4 lmp_mpi", 32, "mpiexec -n 32 lmp_mpi -in lmp.in"),
        ("mpirun -np 2 lmp_mpi -in lmp.in", 6, "mpirun -np 6 lmp_mpi -in lmp.in"),
        ("/opt/bin/mpirun  -np 2   lmp", 6, "/opt/bin/mpirun  -np 6   lmp -in lmp.in"),
        ("srun --ntasks=4 lmp -in lmp.in", 8, "srun --ntasks=8 lmp -in lmp.in"),
        ("srun lmp_mpi -in lmp.in", 8, "srun -n 8 lmp_mpi -in lmp.in"),
    ],
)
def test_launcher_count_set(command, n, expected):
    assert run(command, n)[0] == expected


def test_launcher_after_module_load_vasp_style():
    cmd, env, notes = parallel_command(
        "module load vasp && mpiexec -n 1 vasp_std",
        32,
        default="mpiexec -n {n} vasp_std",
    )
    assert cmd == "module load vasp && mpiexec -n 32 vasp_std"
    assert env == {} and len(notes) == 1


def test_launcher_count_kept_when_threads_per_core_is_one():
    cmd, _, notes = run("mpiexec -n 4 lmp_mpi -in lmp.in", 1)
    assert cmd == "mpiexec -n 4 lmp_mpi -in lmp.in"
    assert len(notes) == 1


def test_launcher_word_inside_a_path_is_not_a_launcher():
    # 'srun' only as a whole word: a binary called lmp_srun_test is a binary
    cmd, _, _ = run("lmp_srun_test", 2)
    assert cmd == "mpiexec -n 2 --oversubscribe lmp_srun_test -in lmp.in"


# ---- the LAMMPS run nodes ----------------------------------------------------
def _bundle(tmp_path):
    return lammps.LammpsIOBundle(
        structure=bulk("Al", cubic=True),
        potential="none",
        working_directory=str(tmp_path),
        lammps_input_string="# test\n",
        lammps_structure_string="# data\n",
    )


@pytest.fixture
def captured(monkeypatch):
    calls = {}

    def fake_run(command, **kw):
        calls["command"], calls["env"] = command, kw["env"]
        return types.SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(lammps.subprocess, "run", fake_run)
    monkeypatch.setattr(lammps, "run_external", fake_run)
    monkeypatch.delenv("ASE_LAMMPSRUN_COMMAND", raising=False)
    monkeypatch.delenv("PYIRON_CORES", raising=False)
    return calls


@pytest.mark.parametrize("node", ["RunLammpsBase", "RunLammpsCalculation"])
def test_node_script_follows_threads_per_core(tmp_path, captured, node):
    getattr(lammps, node)._original_func(
        io_bundle=_bundle(tmp_path), lmp_command=f"{BRUNNER} 32", threads_per_core=64
    )
    assert captured["command"] == f"{BRUNNER} 64"
    assert captured["env"]["PYIRON_CORES"] == "64"


@pytest.mark.parametrize("node", ["RunLammpsBase", "RunLammpsCalculation"])
def test_node_default_command_unchanged(tmp_path, captured, node):
    getattr(lammps, node)._original_func(
        io_bundle=_bundle(tmp_path), threads_per_core=4
    )
    assert captured["command"] == "mpiexec -n 4 --oversubscribe lmp_mpi -in lmp.in"
    assert "PYIRON_CORES" not in captured["env"]


def test_node_ase_lammpsrun_command(tmp_path, captured, monkeypatch):
    monkeypatch.setenv("ASE_LAMMPSRUN_COMMAND", "mpiexec -n 2 lmp_serial")
    lammps.RunLammpsBase._original_func(io_bundle=_bundle(tmp_path), threads_per_core=8)
    assert captured["command"] == "mpiexec -n 8 lmp_serial -in lmp.in"


def test_node_debug_runs_nothing(tmp_path, captured):
    _, output = lammps.RunLammpsBase._original_func(
        io_bundle=_bundle(tmp_path),
        lmp_command=BRUNNER,
        threads_per_core=64,
        debug=True,
    )
    assert output == str(tmp_path) and captured == {}


def test_nodes_keep_the_injected_port_name():
    # aiflow injects the executor's threads_per_core by parameter name
    import inspect

    for node in (lammps.RunLammpsBase, lammps.RunLammpsCalculation):
        assert "threads_per_core" in inspect.signature(node._original_func).parameters


def test_subprocess_is_still_the_module_attribute():
    # the fixture patches lammps.subprocess.run; make sure that is what runs
    assert lammps.subprocess is subprocess


# ---- ranks_used: the count a run uses (for recording) ---------------------------
@pytest.mark.parametrize(
    "command, n, expected",
    [
        (None, 4, 4),
        (None, None, 1),
        ("lmp_mpi", 16, 16),
        (BRUNNER, 64, 64),
        (f"{BRUNNER} 32", 64, 64),
        (f"{BRUNNER} 32", 1, 32),
        ("mpiexec -n 4 lmp_mpi", 1, 4),
        ("mpiexec -n 4 lmp_mpi", 12, 12),
        ("module load lammps && srun lmp", 6, 6),
    ],
)
def test_ranks_used(command, n, expected):
    assert ranks_used(command, n) == expected
