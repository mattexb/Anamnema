"""The gate never runs the whole suite: it checks a bounded change or refuses before any test."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from anamnema import process_start

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import gate  # noqa: E402

GATE = str(Path(gate.__file__))
DECLARED = {"integration": {"gate": ["gate", "--changed", "origin/development"]}}


def write(root: Path, files: dict[str, str]) -> None:
    for path, body in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")


def git(root: Path, *arguments: str) -> str:
    return process_start.run(
        ["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", *arguments],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def explain(root: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Preview the gate; a preview never runs a test or writes evidence."""
    result = process_start.run(
        [sys.executable, GATE, *arguments, "--explain"], cwd=root, capture_output=True, text=True
    )
    assert not (root / ".pytest_cache").exists() and not (root / "build").exists()
    return result


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A committed project: one source module, its test, an unrelated test, a packaged page."""
    write(
        tmp_path,
        {
            "git-lines.json": json.dumps(DECLARED),
            "src/anamnema/page.py": 'TEMPLATE = "page.html"\n',
            "src/anamnema/page.html": "<p></p>\n",
            "tests/test_page.py": "from anamnema import page\n\nassert page.TEMPLATE\n",
            "tests/test_other.py": "",
        },
    )
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "--", ".")
    git(tmp_path, "commit", "-qm", "fixture")
    return tmp_path


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        ((), "no base: the gate checks a change, never the whole suite"),
        (("--changed", "no-such-ref"), "base 'no-such-ref' is not a commit"),
    ],
)
def test_without_a_trusted_base_it_refuses_and_names_the_bounded_run(repo, arguments, reason):
    result = explain(repo, *arguments)
    assert result.returncode == gate.REFUSED
    assert f"gate: unbounded: {reason}" in result.stdout
    assert "gate: the bounded run is: gate --changed origin/development" in result.stdout
    assert "pytest" not in result.stdout


def test_a_packaged_file_selects_the_tests_of_the_module_that_names_it(repo):
    write(repo, {"src/anamnema/page.html": "<p>changed</p>\n"})
    result = explain(repo, "--changed", "HEAD")
    assert result.returncode == 0, result.stdout
    assert "gate: select tests/test_page.py: src/anamnema/page.html" in result.stdout
    assert "tests/test_other.py" not in result.stdout


def test_a_selection_of_every_test_file_is_refused(repo):
    write(repo, {"tests/test_other.py": "from anamnema import page\n\nassert page.TEMPLATE\n"})
    git(repo, "commit", "-qam", "both tests read the page")
    write(repo, {"src/anamnema/page.py": 'TEMPLATE = "other.html"\n'})
    result = explain(repo, "--changed", "HEAD")
    assert result.returncode == gate.REFUSED
    assert "the selection is all 2 test files: the whole suite, not a bound" in result.stdout


def test_the_identity_covers_every_kind_of_change_and_leaves_the_index(repo, monkeypatch):
    monkeypatch.chdir(repo)
    clean = gate.identity()
    index = git(repo, "write-tree").strip()
    seen = {clean["worktree"]}
    for change in (
        lambda: write(repo, {"notes.txt": "untracked\n"}),
        lambda: write(repo, {"tests/test_other.py": "# unstaged\n"}),
        lambda: git(repo, "add", "--", "tests/test_other.py"),
        lambda: (repo / "src/anamnema/page.html").unlink(),
    ):
        change()
        seen.add(gate.identity()["worktree"])
    assert len(seen) == 4  # staging an unchanged file leaves the content as it was
    assert git(repo, "ls-files", "--", "notes.txt") == ""
    assert gate.identity()["index"] != index  # only the git add above moved the real index


def test_a_run_whose_inputs_change_fails_and_keeps_its_evidence(repo, monkeypatch):
    monkeypatch.chdir(repo)
    write(repo, {"src/anamnema/page.py": 'TEMPLATE = "page.htm" + "l"\n'})
    # The checks "run" (the last one recorded) and a new source file lands while they do.
    monkeypatch.setattr(
        gate,
        "_checked",
        lambda base, root, checks, record: (
            record.append({"command": checks[-1][:1], "exit": 0})
            or write(root, {"src/anamnema/late.py": ""})
            or 0
        ),
    )
    assert gate.main(["--changed", "HEAD"]) == 1
    (kept,) = (repo / "build" / "gate").glob("*.json")
    evidence = json.loads(kept.read_text(encoding="utf-8"))
    head = git(repo, "rev-parse", "HEAD").strip()
    assert evidence["base"] == "HEAD" and evidence["fork_point"] == evidence["head"] == head
    assert evidence["selection"] == {"tests/test_page.py": ["src/anamnema/page.py"]}
    assert evidence["commands"] == [{"command": ["pytest"], "exit": 0}]
    assert evidence["candidate"]["worktree"] != git(repo, "write-tree").strip()
    assert evidence["exit"] == 1
