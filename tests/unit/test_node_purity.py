"""Nodes must be pure functions of their inputs.

aiflow stores node results by a hash of the inputs, so a node that draws from
a global random number generator, an unseeded generator or the clock returns
something different for the same hash.  Randomness has to come from a
generator created from a ``seed`` input.
"""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "aiflow_nodes"

# numpy.random names that build a generator; they are fine when given a seed
_GENERATOR_FACTORIES = {"default_rng", "RandomState", "Generator", "SeedSequence"}
_CLOCK_CALLS = {
    "datetime.now",
    "datetime.utcnow",
    "datetime.today",
    "date.today",
    "time.time",
    "time.time_ns",
    "uuid.uuid1",
    "uuid.uuid4",
    "os.urandom",
}

# (path relative to aiflow_nodes/, call) that are unseeded on purpose
ALLOWED = {
    # seed=None is the documented way to ask for a different draw every time
    ("atomistic/structure/transform.py", "np.random.default_rng"),
}


def _dotted(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _is_unseeded(call: ast.Call) -> bool:
    args = [*call.args, *(kw.value for kw in call.keywords)]
    return not args or all(
        isinstance(a, ast.Constant) and a.value is None for a in args
    )


def impure_calls(source: str) -> list[tuple[int, str]]:
    """Line numbers and names of the calls in *source* that are not reproducible."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        name = _dotted(node.func)
        parts = name.split(".")
        if parts[0] in {"np", "numpy"} and parts[1:2] == ["random"]:
            if len(parts) < 3:
                continue
            if parts[2] in _GENERATOR_FACTORIES:
                if _is_unseeded(node):
                    found.append((node.lineno, name))
            else:  # np.random.rand, .normal, .seed, ...: the global generator
                found.append((node.lineno, name))
        else:
            stdlib_random = parts[0] == "random" and len(parts) == 2
            clock = parts[0] == "secrets" or ".".join(parts[-2:]) in _CLOCK_CALLS
            if stdlib_random or clock:
                found.append((node.lineno, name))
    return found


def _scan(path: Path) -> list[tuple[int, str]]:
    rel = path.relative_to(SRC).as_posix()
    return [
        (line, name)
        for line, name in impure_calls(path.read_text())
        if (rel, name) not in ALLOWED
    ]


@pytest.mark.parametrize(
    "path",
    sorted(p for p in SRC.rglob("*.py") if "__pycache__" not in p.parts),
    ids=lambda p: p.relative_to(SRC).as_posix(),
)
def test_module_draws_no_unseeded_randomness(path):
    assert not _scan(path), (
        f"{path.relative_to(SRC)} calls non-reproducible functions {_scan(path)}; "
        "take a `seed` input and use numpy.random.default_rng(seed)"
    )


def test_checker_finds_what_it_should():
    source = (
        "import numpy as np, random\n"
        "from datetime import datetime\n"
        "a = np.random.rand(3)\n"
        "b = np.random.default_rng()\n"
        "c = np.random.default_rng(None)\n"
        "d = random.choice([1, 2])\n"
        "e = datetime.now()\n"
        "ok = np.random.default_rng(42)\n"
        "ok2 = np.random.default_rng(seed)\n"
    )
    assert [name for _, name in impure_calls(source)] == [
        "np.random.rand",
        "np.random.default_rng",
        "np.random.default_rng",
        "random.choice",
        "datetime.now",
    ]
