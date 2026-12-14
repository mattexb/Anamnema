"""Verify the gate selects affected callers and only narrows known metadata changes."""

import sys
from pathlib import Path

import pytest

from anamnema import process_start

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import gate  # noqa: E402
import gate_scope  # noqa: E402

GIT_LINES = '{"integration": {"gate": ["gate", "--changed", "origin/development"]}}'


def test_release_version_only_preserves_lock_and_manifest():
    manifest = '[project]\nname="anamnema"\nversion="1"\n'
    lock = '[[package]]\nname="anamnema"\nsource={editable="."}\nversion="1"\n'
    old = manifest, lock
    new = manifest.replace('"1"', '"2"'), lock.replace('"1"', '"2"')
    assert gate_scope.release_version_only(old, new)
    assert not gate_scope.release_version_only(old, (new[0], lock))
    assert not gate_scope.release_version_only(old, (new[0], new[1] + "extra = true\n"))
    assert not gate_scope.release_version_only(old, (new[0] + 'dependencies=["x"]\n', new[1]))


def put(root, path, text):
    dest = root / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text)


def test_callers_imports_test_helpers_and_subprocesses(tmp_path):
    files = {
        "src/anamnema/data.py": "VALUE = 1\nOTHER = 2\n",
        "src/anamnema/service.py": "from . import data\n\ndef serve():\n    return data.VALUE\n",
        "tests/test_helper.py": (
            "from anamnema import service\n\ndef fixture():\n    return service.serve()\n"
        ),
        "tests/test_consumer.py": (
            "from test_helper import fixture\n\ndef test_it():\n    fixture()\n"
        ),
        "tests/test_subprocess.py": "probe = 'from anamnema.service import app'",
        "tools/checker.py": "",
        "tests/test_checker.py": "TOOL = Path('tools') / 'checker.py'",
        "tests/test_unrelated.py": "",
    }
    for path, body in files.items():
        put(tmp_path, path, body)
    selection = gate_scope.affected(tmp_path, {"src/anamnema/data.py": {1}}, {})
    assert selection.tests == dict.fromkeys(
        ["tests/test_consumer.py", "tests/test_helper.py", "tests/test_subprocess.py"],
        ["src/anamnema/data.py"],
    )
    assert selection.unresolved == [] and selection.total == 5
    by_name = gate_scope.affected(tmp_path, {"tools/checker.py": None}, {})
    assert by_name.tests == {"tests/test_checker.py": ["tools/checker.py"]}
    # OTHER (line 2) is used by nothing: no test can show the change, so it is not bounded.
    unused = gate_scope.affected(tmp_path, {"src/anamnema/data.py": {2}}, {})
    assert unused.tests == {}
    assert unused.unresolved == ["src/anamnema/data.py: no test reaches what it changed"]
    orphan = gate_scope.affected(
        tmp_path, {"src/anamnema/orphan.py": None, "tests/test_helper.py": None}, {}
    )
    assert orphan.unresolved == ["src/anamnema/orphan.py: no test reaches what it changed"]


DISPATCH = {
    "src/anamnema/flag.py": "def run_flag(args):\n    return 1\n",
    "src/anamnema/other.py": "def run_other(args):\n    return 2\n",
    "src/anamnema/shared.py": "def parse(argv):\n    return argv\n",
    "src/anamnema/cli.py": (
        "from anamnema.flag import run_flag\n"
        "from anamnema.other import run_other\n"
        "from anamnema.shared import parse\n"
        "ROUTES = {'flag': run_flag, 'other': run_other}\n"
        "def build(commands):\n"
        "    run_flag(commands.add_parser('flag'))\n"
        "def main(argv):\n"
        "    return ROUTES[parse(argv)[0]](argv)\n"
    ),
    "tests/test_flag_command.py": (
        "from anamnema import cli\ndef test_it():\n    cli.main(['flag'])\n"
    ),
    "tests/test_other_command.py": (
        "from anamnema import cli\ndef test_it():\n    cli.main(['other'])\n"
    ),
    "tests/test_flag.py": (
        "from anamnema.flag import run_flag\ndef test_it():\n    run_flag(None)\n"
    ),
    "tests/test_unrelated.py": "",
}


def test_a_dispatcher_reaches_only_the_tests_naming_the_changed_command(tmp_path):
    for path, body in DISPATCH.items():
        put(tmp_path, path, body)
    leaf = gate_scope.affected(tmp_path, {"src/anamnema/flag.py": {2}}, {})
    assert sorted(leaf.tests) == ["tests/test_flag.py", "tests/test_flag_command.py"]
    # The dispatcher's own unconditional path reaches every command's tests: genuinely shared.
    shared = gate_scope.affected(tmp_path, {"src/anamnema/shared.py": {2}}, {})
    assert sorted(shared.tests) == ["tests/test_flag_command.py", "tests/test_other_command.py"]


def test_code_that_runs_at_import_reaches_every_importer(tmp_path):
    for path, body in DISPATCH.items():
        put(tmp_path, path, body)
    put(tmp_path, "src/anamnema/other.py", "def run_other(args):\n    return 2\nrun_other(None)\n")
    at_import = gate_scope.affected(tmp_path, {"src/anamnema/other.py": {3}}, {})
    # Both command tests import cli, which imports other; the leaf flag test does not.
    assert sorted(at_import.tests) == ["tests/test_flag_command.py", "tests/test_other_command.py"]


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
            gate.__file__,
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
    put(
        tmp_path,
        "src/anamnema/cli.py",
        "from anamnema import reader\ndef main():\n    reader.value",
    )
    put(tmp_path, "src/anamnema/reader.py", "value=0")
    put(tmp_path, "src/anamnema/entrypoint.py", "from anamnema.cli import main")
    put(tmp_path, "tests/test_command.py", "from anamnema import entrypoint\nentrypoint.main()")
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
        "uv.lock",
        "src/anamnema/config/data.json",
    ],
)
def test_unknown_impact_is_refused_before_any_test(tmp_path, path, snapshot):
    put(tmp_path, "git-lines.json", GIT_LINES)
    put(tmp_path, "tests/test_any.py", "")
    put(tmp_path, path, "")
    snapshot()
    (tmp_path / path).unlink()
    result = preview(tmp_path)
    assert result.returncode == 2 and "gate: unbounded:" in result.stdout
    assert "gate: the bounded run is: gate --changed origin/development" in result.stdout
    assert "gate: pytest" not in result.stdout


@pytest.mark.parametrize("path", ["src/anamnema/missing.py", "tools/layers.py"])
def test_a_deleted_module_nothing_imports_needs_no_test(tmp_path, path, snapshot):
    put(tmp_path, path, "")
    snapshot()
    (tmp_path / path).unlink()
    result = preview(tmp_path)
    assert result.returncode == 0 and "gate: pytest" not in result.stdout


def test_a_moved_file_carries_its_allowance_once(tmp_path, snapshot):
    path = "tools/layers_baseline.json"
    put(tmp_path, path, '{"src/anamnema/old.py::single-caller": 2}')
    put(tmp_path, "src/anamnema/old.py", "def one():\n    return 1\n")
    put(tmp_path, "tests/test_old.py", "from anamnema import old\nold.one()\n")
    put(tmp_path, "tests/test_other.py", "")
    snapshot()
    process_start.run(
        ["git", "mv", "src/anamnema/old.py", "src/anamnema/new.py"], cwd=tmp_path, check=True
    )
    put(tmp_path, "tests/test_old.py", "from anamnema import new\nnew.one()\n")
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
