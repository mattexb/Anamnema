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
