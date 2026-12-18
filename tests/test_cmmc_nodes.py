"""``CMMC_SlurmExecutor``: the cluster's queues and hyperthreading.

Nothing is submitted: executorlib's executor is replaced by a recorder.
"""

import os
import re

import pytest

from aiflow_nodes import CMMCNodes as cmmc

CMMG_SH = """\
#!/bin/bash
#SBATCH --ntasks={{cores}}
{%- if cores < 256 %}
#SBATCH --partition=s.cmmg
{%- else %}
#SBATCH --partition=p.cmmg
#SBATCH --nodes={{ (cores / 256)|round(0, 'ceil')|int }}
{%- endif %}
{%- if run_time_max %}
#SBATCH --time={{ [1, run_time_max // 60]|max }}
{%- endif %}
#SBATCH --hint=nomultithread
#SBATCH --job-name={{job_name}}
#SBATCH --chdir={{working_directory}}

{{command}}
"""

QUEUE_YAML = """\
queue_type: SLURM
queue_primary: cmti
queues:
  cmti: {cores_max: 1200, cores_min: 1, run_time_max: 345600, script: cmti.sh}
  cmmg: {cores_max: 2560, cores_min: 1, run_time_max: 345600, script: cmmg.sh}
"""


@pytest.fixture
def queues(tmp_path, monkeypatch):
    (tmp_path / "queue.yaml").write_text(QUEUE_YAML)
    (tmp_path / "cmmg.sh").write_text(CMMG_SH)
    (tmp_path / "cmti.sh").write_text(
        "#!/bin/bash\n#SBATCH --ntasks={{cores}}\n{{command}}\n"
    )
    monkeypatch.setattr(cmmc, "CMMC_QUEUE_DIRECTORY", str(tmp_path))
    return str(tmp_path)


@pytest.fixture
def captured(monkeypatch, tmp_path):
    """Record SlurmClusterExecutor's arguments instead of building one."""
    import executorlib

    seen = {}

    class Recorder:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def shutdown(self, *args, **kwargs):
            pass

    monkeypatch.setattr(executorlib, "SlurmClusterExecutor", Recorder)
    monkeypatch.setitem(seen, "cache", str(tmp_path / "cache"))
    return seen


def _run(captured, **kwargs):
    cmmc.CMMC_SlurmExecutor._original_func(cache_directory=captured["cache"], **kwargs)
    return captured["resource_dict"]


def _render(template, ranks):
    from jinja2 import Template

    return Template(template).render(
        cores=ranks,
        run_time_max=3600,
        job_name="j",
        working_directory="/w",
        command="x",
    )


@pytest.mark.parametrize(
    "queue, cores, ht, ranks, partition, nodes",
    [
        ("cmmg", 64, True, 128, "s.cmmg", 1),
        ("cmmg", 64, False, 64, "s.cmmg", 1),
        ("cmmg", 128, True, 256, "s.cmmg", 1),
        ("cmmg", 256, True, 512, "p.cmmg", 1),
        ("cmmg", 300, True, 600, "p.cmmg", 2),
        ("cmti", 20, True, 20, "s.cmfe", 1),
        ("cmti", 80, True, 80, "p.cmfe", 2),
    ],
)
def test_resources(queue, cores, ht, ranks, partition, nodes):
    r = cmmc.cmmc_resources(queue, cores, ht)
    assert (r["ranks"], r["partition"], r["nodes"]) == (ranks, partition, nodes)


@pytest.mark.parametrize(
    "queue, cores",
    [("cmmg", 0), ("cmmg", 2561), ("cmti", 1201), ("cmti_large", 39), ("cmfe", 1)],
)
def test_resources_outside_the_queue_raise(queue, cores):
    with pytest.raises(ValueError):
        cmmc.cmmc_resources(queue, cores)


@pytest.mark.parametrize("cores", [64, 128, 255, 256, 300])
def test_the_script_books_physical_cores(queues, captured, cores):
    rd = _run(captured, queue="cmmg", cores=cores)
    expected = cmmc.cmmc_resources("cmmg", cores)
    assert captured["pysqa_config_directory"] is None and "queue" not in rd
    assert rd["threads_per_core"] == 2 * cores
    script = _render(rd["submission_template"], 2 * cores)
    assert script.startswith("#!/bin/bash\n")
    assert f"#SBATCH --ntasks={2 * cores}\n" in script
    assert "#SBATCH --ntasks-per-core=2\n" in script and "nomultithread" not in script
    assert f"#SBATCH --partition={expected['partition']}\n" in script
    nodes = re.findall(r"--nodes=(\d+)", script)
    assert nodes == ([str(expected["nodes"])] if cores >= 256 else [])


@pytest.mark.parametrize("queue, ht", [("cmmg", False), ("cmti", True)])
def test_one_rank_per_core_uses_the_pysqa_queue(queues, captured, queue, ht):
    rd = _run(captured, queue=queue, cores=20, hyperthreading=ht)
    assert captured["pysqa_config_directory"] == queues
    assert (rd["queue"], rd["threads_per_core"]) == (queue, 20)
    assert rd["submission_template"] == ""


def test_run_time_limit(queues, captured):
    with pytest.raises(ValueError, match="run_time_max"):
        _run(captured, run_time_max=345601)


def test_part_of_a_node_is_reported(queues, captured, capsys):
    _run(captured, cores=300)
    assert "2 whole cmmg nodes (512 cores)" in capsys.readouterr().out


def test_a_changed_site_script_raises():
    with pytest.raises(ValueError, match="script changed"):
        cmmc._hyperthreading_template("#!/bin/bash\n{{command}}\n", 2)


def test_node_ports():
    node = cmmc.CMMC_SlurmExecutor()
    assert node.inputs["queue"].value == "cmmg" and node.inputs["cores"].value == 64


@pytest.mark.skipif(
    not os.path.isdir(cmmc.CMMC_QUEUE_DIRECTORY), reason="not on the CMMC cluster"
)
def test_the_recorded_limits_match_the_cluster():
    import yaml

    with open(os.path.join(cmmc.CMMC_QUEUE_DIRECTORY, "queue.yaml")) as f:
        site = yaml.safe_load(f)["queues"]
    for name, q in cmmc.CMMC_QUEUES.items():
        assert {k: q[k] for k in site[name]} == site[name]
    with open(os.path.join(cmmc.CMMC_QUEUE_DIRECTORY, "cmmg.sh")) as f:
        script = _render(cmmc._hyperthreading_template(f.read(), 2), 256)
    assert "--partition=s.cmmg\n" in script and "--ntasks=256\n" in script
