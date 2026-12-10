"""The integration gate reuses a passing run only for the exact staged tree and fork point."""

import fcntl
import importlib.util
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from anamnema import process_start

TOOLS = Path(__file__).resolve().parents[1] / "tools"


sys.path.insert(0, str(TOOLS))
_spec = importlib.util.spec_from_file_location("gate_tool", TOOLS / "gate.py")
assert _spec is not None and _spec.loader is not None
gate: ModuleType = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)


def git(root: Path, *arguments: str) -> str:
    """Run git in ``root``; a failure shows git's own error."""
    done = process_start.run(
        ["git", "-C", str(root), *arguments], check=False, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    for name, value in (
        ("GIT_AUTHOR_NAME", "fixture"),
        ("GIT_AUTHOR_EMAIL", "fixture@example.invalid"),
        ("GIT_COMMITTER_NAME", "fixture"),
        ("GIT_COMMITTER_EMAIL", "fixture@example.invalid"),
    ):
        monkeypatch.setenv(name, value)
    git(tmp_path, "init", "-q", "-b", "line")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    git(tmp_path, "add", "a.py")
    git(tmp_path, "commit", "-q", "-m", "base")
    git(tmp_path, "switch", "-q", "-c", "work")
    (tmp_path / "a.py").write_text("x = 2\n", encoding="utf-8")
    git(tmp_path, "add", "a.py")
    monkeypatch.chdir(tmp_path)
    yield tmp_path


def counting(monkeypatch: pytest.MonkeyPatch, code: int = 0) -> list[str]:
    runs: list[str] = []

    def checked(base: str) -> int:
        runs.append(base)
        return code

    monkeypatch.setattr(gate, "checked", checked)
    return runs


def test_a_passing_staged_tree_is_reused_and_nothing_else(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = counting(monkeypatch)
    assert gate.main(["--changed", "line"]) == 0
    assert gate.main(["--changed", "line", "--reuse"]) == 0
    assert len(runs) == 1
    (repo / "a.py").write_text("x = 3\n", encoding="utf-8")
    git(repo, "add", "a.py")
    assert gate.main(["--changed", "line", "--reuse"]) == 0
    assert len(runs) == 2


def test_the_reused_tree_is_the_index_and_survives_its_commit(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = counting(monkeypatch)
    assert gate.main(["--changed", "line"]) == 0
    git(repo, "commit", "-q", "-m", "work")
    assert gate.main(["--changed", "line", "--reuse"]) == 0
    assert len(runs) == 1


def test_a_moved_base_runs_the_gate(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs = counting(monkeypatch)
    assert gate.main(["--changed", "line"]) == 0
    git(repo, "commit", "-q", "-m", "work")
    git(repo, "switch", "-q", "line")
    (repo / "b.py").write_text("y = 1\n", encoding="utf-8")
    git(repo, "add", "b.py")
    git(repo, "commit", "-q", "-m", "the line moved")
    git(repo, "switch", "-q", "work")
    git(repo, "merge", "-q", "--no-edit", "line")
    assert gate.main(["--changed", "line", "--reuse"]) == 0
    assert len(runs) == 2


@pytest.mark.parametrize("dirt", ["untracked", "unstaged"])
def test_a_dirty_checkout_certifies_nothing(
    repo: Path, monkeypatch: pytest.MonkeyPatch, dirt: str
) -> None:
    runs = counting(monkeypatch)
    if dirt == "untracked":
        (repo / "helper.py").write_text("HELP = 1\n", encoding="utf-8")
    else:
        (repo / "a.py").write_text("x = 9\n", encoding="utf-8")
    assert gate.main(["--changed", "line"]) == 0  # a local run may run dirty
    assert gate.receipts() == []
    assert gate.main(["--changed", "line", "--reuse"]) == 1  # the integration gate may not
    assert len(runs) == 1


def test_a_failed_run_certifies_nothing(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    counting(monkeypatch, code=1)
    assert gate.main(["--changed", "line"]) == 1
    assert gate.receipts() == []


def test_a_tree_changed_during_the_run_certifies_nothing(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs: list[str] = []

    def checked(base: str) -> int:
        runs.append(base)  # a new value each run, so every run changes the tree
        (repo / "a.py").write_text(f"x = {len(runs) + 4}\n", encoding="utf-8")
        git(repo, "add", "a.py")
        return 0

    monkeypatch.setattr(gate, "checked", checked)
    assert gate.main(["--changed", "line"]) == 0  # local: green, but certifies nothing
    assert gate.receipts() == []
    git(repo, "add", "a.py")
    assert gate.main(["--changed", "line", "--reuse"]) == 1  # integration: no false green
    assert gate.receipts() == []


def test_a_fresh_failure_withdraws_the_older_pass(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    counting(monkeypatch)
    assert gate.main(["--changed", "line"]) == 0
    assert len(gate.receipts()) == 1
    counting(monkeypatch, code=1)
    assert gate.main(["--changed", "line"]) == 1  # a forced fresh run fails
    assert gate.receipts() == []
    failing = counting(monkeypatch, code=1)
    assert gate.main(["--changed", "line", "--reuse"]) == 1  # runs, and the failure stands
    assert failing == ["line"]


def test_an_interrupted_run_withdraws_the_older_pass_and_only_it(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    counting(monkeypatch)
    assert gate.main(["--changed", "line"]) == 0
    other = {"tree": "another", "base": "another", "mode": "changed"}
    gate.record(other, passed=True)

    def interrupted(base: str) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(gate, "checked", interrupted)
    with pytest.raises(KeyboardInterrupt):
        gate.main(["--changed", "line"])  # a forced fresh run, stopped midway
    assert gate.receipts() == [other]


def test_an_unreadable_receipt_file_runs_the_gate(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = counting(monkeypatch)
    gate.receipts_file().write_text("not json", encoding="utf-8")
    assert gate.main(["--changed", "line", "--reuse"]) == 0
    assert runs == ["line"]
    gate.receipts_file().write_text('{"tree": "x"}', encoding="utf-8")
    assert gate.receipts() == []


def test_receipts_keep_only_the_newest(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gate, "KEPT_RECEIPTS", 2)
    for number in range(3):
        gate.record({"tree": str(number), "base": "b", "mode": "changed"}, passed=True)
    assert [entry["tree"] for entry in gate.receipts()] == ["1", "2"]


def test_reuse_without_a_base_is_refused(repo: Path) -> None:
    with pytest.raises(SystemExit):
        gate.main(["--reuse"])


def test_another_worktree_cannot_restore_a_withdrawn_pass(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """B reads the receipts, A's fresh run fails meanwhile, then B writes: A stays withdrawn."""
    other = repo.parent / f"{repo.name}-b"
    git(repo, "worktree", "add", "-q", "--detach", str(other))
    shared = gate.receipts_file()
    monkeypatch.chdir(other)
    assert gate.receipts_file() == shared  # both worktrees share one receipt file
    monkeypatch.chdir(repo)
    who = threading.local()
    who.name = "main"  # a worker thread sets its own
    entry = {name: {"tree": name, "base": "fork", "mode": "changed"} for name in "AB"}

    def candidate(base: str) -> dict[str, str]:
        return entry[who.name]

    def checked(base: str) -> int:
        return 0 if who.name == "B" else 1

    monkeypatch.setattr(gate, "candidate", candidate)
    monkeypatch.setattr(gate, "checked", checked)
    b_read, release_b, a_held = threading.Event(), threading.Event(), threading.Event()
    real_receipts, real_flock = gate.receipts, fcntl.flock
    reads = {"B": 0}

    def receipts() -> list[dict[str, str]]:
        found = real_receipts()
        if getattr(who, "name", "main") == "B":
            reads["B"] += 1
            if reads["B"] == 2:  # B's final write: it has read the list and is about to write
                b_read.set()
                release_b.wait()
        return found

    def flock(handle: Any, flags: int) -> None:
        if getattr(who, "name", "main") == "A" and flags == fcntl.LOCK_EX:
            a_held.set()  # A found the lock taken and is about to wait for it
        real_flock(handle, flags)

    monkeypatch.setattr(gate, "receipts", receipts)
    monkeypatch.setattr(gate.fcntl, "flock", flock)
    gate.record(entry["A"], passed=True)
    exits: dict[str, int] = {}

    def run(name: str) -> None:
        who.name = name
        exits[name] = gate.main(["--changed", "line"])
        if name == "A":
            a_held.set()  # without the lock A finishes instead of waiting

    b = threading.Thread(target=run, args=("B",))
    b.start()
    assert b_read.wait(10)
    a = threading.Thread(target=run, args=("A",))
    a.start()
    assert a_held.wait(10)
    release_b.set()
    b.join(10)
    a.join(10)
    assert exits == {"B": 0, "A": 1}
    assert real_receipts() == [entry["B"]]
    assert "waiting for it" in capsys.readouterr().out
    who.name = "A"
    again = counting(monkeypatch, code=1)
    assert gate.main(["--changed", "line", "--reuse"]) == 1  # A runs again and still fails
    assert again == ["line"]


def test_an_interrupted_run_releases_the_lock(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(base: str) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(gate, "checked", interrupted)
    with pytest.raises(KeyboardInterrupt):
        gate.main(["--changed", "line"])
    with gate.receipts_file().with_name(gate.LOCK).open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)  # raises if the lock was kept
