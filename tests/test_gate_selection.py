"""Verify the gate selects affected callers and only narrows known metadata changes."""

import sys
from pathlib import Path

import pytest

from anamnema import process_start

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import gate_scope  # noqa: E402


def put(root, path, text):
    dest = root / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text)


def test_callers_imports_test_helpers_and_subprocesses(tmp_path):
    files = {
        "src/anamnema/data.py": "",
        "src/anamnema/service.py": "from . import data",
        "tests/test_helper.py": "from anamnema import service",
        "tests/test_consumer.py": "from test_helper import fixture",
        "tests/test_subprocess.py": "probe = 'from anamnema.service import app'",
        "tests/test_unrelated.py": "",
    }
    for path, body in files.items():
        put(tmp_path, path, body)
    assert gate_scope.affected(tmp_path, ["src/anamnema/data.py"], set()) == [
        "tests/test_consumer.py",
        "tests/test_helper.py",
        "tests/test_subprocess.py",
    ]
    assert (
        gate_scope.affected(tmp_path, ["src/anamnema/orphan.py", "tests/test_helper.py"], set())
        is None
    )


def test_entry_point_only_and_dependency_changes():
    before = '[project]\ndependencies=[]\n[project.scripts]\nanamnema="anamnema.cli:main"'
    after = before.replace("cli:main", "entrypoint:main")
    assert gate_scope.script_targets(before, after) == {"anamnema.cli", "anamnema.entrypoint"}
    assert gate_scope.script_targets(before, after.replace("=[]", '=["newlib"]')) is None
    assert gate_scope.script_targets(before, before + "\n# comment") == set()


def preview(root):
    result = process_start.run(
        [
            sys.executable,
            str(Path(gate_scope.__file__).with_name("gate.py")),
            "--changed",
            "HEAD",
            "--explain",
        ],
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert not (root / ".pytest_cache").exists()
    assert not (root / ".coverage").exists()
    return result


@pytest.fixture
def snapshot(tmp_path):
    def save():
        for args in (
            ["init", "-q"],
            ["add", "--", "."],
            [
                "-c",
                "user.name=fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "commit",
                "--allow-empty",
                "-qm",
                "fixture",
            ],
        ):
            process_start.run(["git", *args], cwd=tmp_path, check=True)

    return save


def test_manifest_and_baseline_do_not_mask_source_impact(tmp_path, snapshot):
    old = '[project.scripts]\nanamnema="anamnema.cli:main"'
    put(tmp_path, "pyproject.toml", old)
    put(tmp_path, "tools/layers_baseline.json", '{"module":3}')
    put(tmp_path, "src/anamnema/cli.py", "from anamnema import reader")
    put(tmp_path, "src/anamnema/reader.py", "")
    put(tmp_path, "src/anamnema/entrypoint.py", "from anamnema.cli import main")
    put(tmp_path, "tests/test_command.py", "from anamnema import entrypoint")
    put(tmp_path, "tests/test_other.py", "")
    snapshot()
    put(tmp_path, "pyproject.toml", old.replace("cli:main", "entrypoint:main"))
    put(tmp_path, "tools/layers_baseline.json", '{"module":2}')
    put(tmp_path, "src/anamnema/reader.py", "value=1")
    result = preview(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "python tools/check_launcher.py" in result.stdout
    assert "anamnema --help" in result.stdout
    pytest_cmd = next(
        line for line in result.stdout.splitlines() if line.startswith("gate: pytest")
    )
    assert "tests/test_command.py" in pytest_cmd and "tests/test_other.py" not in pytest_cmd


def test_ratchet_tightening_only(tmp_path, snapshot):
    path = "tools/layers_baseline.json"
    put(tmp_path, path, '{"module":3}')
    snapshot()
    put(tmp_path, path, '{"module":2}')
    result = preview(tmp_path)
    assert result.returncode == 0 and "pytest" not in result.stdout
    put(tmp_path, path, '{"module":4}')
    result = preview(tmp_path)
    assert result.returncode != 0 and "baseline increased" in result.stderr


@pytest.mark.parametrize(
    "path",
    [
        "conftest.py",
        "tests/conftest.py",
        "tools/layers.py",
        "uv.lock",
        "src/anamnema/missing.py",
        "src/anamnema/config/data.json",
    ],
)
def test_unknown_impact_requests_full_gate(tmp_path, path, snapshot):
    put(tmp_path, path, "")
    snapshot()
    (tmp_path / path).unlink()
    result = preview(tmp_path)
    assert result.returncode == 0 and "gate: full:" in result.stdout


def test_a_moved_file_carries_its_allowance_once(tmp_path, snapshot):
    path = "tools/layers_baseline.json"
    put(tmp_path, path, '{"src/anamnema/old.py::single-caller": 2}')
    put(tmp_path, "src/anamnema/old.py", "def one():\n    return 1\n")
    put(tmp_path, "tests/test_old.py", "from anamnema import old\n")
    snapshot()
    process_start.run(
        ["git", "mv", "src/anamnema/old.py", "src/anamnema/new.py"], cwd=tmp_path, check=True
    )
    put(tmp_path, path, '{"src/anamnema/new.py::single-caller": 2}')
    result = preview(tmp_path)
    assert result.returncode == 0 and "baseline increased" not in result.stderr
    put(tmp_path, path, '{"src/anamnema/new.py::single-caller": 3}')
    assert "baseline increased" in preview(tmp_path).stderr
    # A copy (the old file still there) is no move: the new key has no allowance.
    put(tmp_path, "src/anamnema/old.py", "def one():\n    return 1\n")
    process_start.run(["git", "add", "--", "src/anamnema/old.py"], cwd=tmp_path, check=True)
    put(tmp_path, path, '{"src/anamnema/new.py::single-caller": 1}')
    assert "baseline increased" in preview(tmp_path).stderr


@pytest.mark.parametrize(
    ("new", "moves", "allowed"),
    [
        ({"b.py::single-caller": 2}, {"b.py": "a.py"}, True),
        ({"b.py::single-caller": 1, "a.py::single-caller": 0}, {"b.py": "a.py"}, False),
        ({"b.py::single-caller": 3}, {"b.py": "a.py"}, False),
        ({"b.py::pass-through": 1}, {"b.py": "a.py"}, False),
        ({"c.py::single-caller": 1}, {"b.py": "a.py"}, False),
        (
            {"b.py::single-caller": 1, "c.py::single-caller": 1},
            {"b.py": "a.py", "c.py": "a.py"},
            False,
        ),
        ({"b.py::single-caller": "2"}, {"b.py": "a.py"}, False),
        ({"b.py::single-caller": -1}, {"b.py": "a.py"}, False),
        ({"b.py::single-caller": True}, {"b.py": "a.py"}, False),
        ({"a.py::single-caller": 1}, {}, True),
        ({"a.py::single-caller": 3}, {}, False),
        ({}, {}, True),
    ],
)
def test_the_baseline_falls_or_moves_and_nothing_else(new, moves, allowed):
    old = {"a.py::single-caller": 2}
    assert (gate_scope.baseline_refusal(old, new, moves) is None) is allowed


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ({"x.py::a": True}, {}, "invalid: old count x.py::a = True"),
        ({"x.py::a": "2"}, {}, "invalid: old count x.py::a = '2'"),
        ({"x.py::a": -1}, {}, "invalid: old count x.py::a = -1"),
        ({"x.py::a": 1.5}, {}, "invalid: old count x.py::a = 1.5"),
        ([], {}, "invalid: the old baseline is not an object"),
        ({}, ["x.py::a"], "invalid: the new baseline is not an object"),
        ({}, None, "invalid: the new baseline is not an object"),
        ({}, {"x.py::a": None}, "invalid: new count x.py::a = None"),
    ],
)
def test_a_malformed_baseline_is_refused_even_where_its_key_is_removed(old, new, reason):
    assert gate_scope.baseline_refusal(old, new, {}) == reason
