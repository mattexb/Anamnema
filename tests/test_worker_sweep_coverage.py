"""Real processes for the pidfd helpers, and a folder whose parent is already gone."""

import os
import signal
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from anamnema import worker_sweep
from anamnema.worker_sweep import identity, pidfd_kill, pidfd_open, remove, signal_member


@pytest.fixture
def sleeper() -> Iterator[subprocess.Popen[bytes]]:
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    try:
        yield child
    finally:
        child.kill()
        child.wait()


def observed(child: subprocess.Popen[bytes]) -> tuple[int, int, int, str]:
    found = identity(child.pid)
    assert found is not None
    return found


def test_a_pidfd_pins_the_process_that_holds_a_pid() -> None:
    descriptor = pidfd_open(os.getpid())
    try:
        assert descriptor > 2
    finally:
        os.close(descriptor)


def test_a_pidfd_kills_exactly_the_process_it_pins(sleeper: subprocess.Popen[bytes]) -> None:
    descriptor = pidfd_open(sleeper.pid)
    try:
        pidfd_kill(descriptor)
    finally:
        os.close(descriptor)
    assert sleeper.wait(timeout=10) == -9


def test_a_member_with_its_observed_identity_is_killed(sleeper: subprocess.Popen[bytes]) -> None:
    session, start, _, _ = observed(sleeper)
    assert session == sleeper.pid
    assert signal_member(sleeper.pid, start, session) == "killed"
    assert sleeper.wait(timeout=10) == -9


def test_a_pid_that_cannot_be_opened_is_a_failure_not_a_kill() -> None:
    assert signal_member(0, 0, 0) == "failed"


def test_a_member_reaped_before_the_signal_counts_as_gone(
    sleeper: subprocess.Popen[bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    session, start, _, _ = observed(sleeper)

    def reaped_after_looking(pid: int) -> tuple[int, int, int, str] | None:
        found = identity(pid)
        sleeper.kill()
        sleeper.wait()
        return found

    monkeypatch.setattr(worker_sweep, "identity", reaped_after_looking)
    assert signal_member(sleeper.pid, start, session) == "gone"


def test_a_folder_whose_parent_directory_is_missing_is_already_absent(tmp_path: Path) -> None:
    assert remove(tmp_path / "missing-parent" / "folder", [tmp_path]) == "absent"
    assert remove(tmp_path / "folder", [tmp_path]) == "absent"


def test_a_process_that_is_gone_has_no_identity(sleeper: subprocess.Popen[bytes]) -> None:
    assert identity(os.getpid()) is not None
    gone = sleeper.pid
    sleeper.kill()
    sleeper.wait()
    assert identity(gone) is None
    assert identity(0) is None


def test_the_standard_library_pidfd_calls_are_used_where_python_has_them(
    sleeper: subprocess.Popen[bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    # This Python build lacks them; supply them, backed by the same kernel calls, and prove
    # the helpers take that path on a build that has them.
    used: list[str] = []

    def stdlib_open(pid: int) -> int:
        used.append("pidfd_open")
        return worker_sweep._syscall(worker_sweep.PIDFD_OPEN, pid, 0)

    def stdlib_send(descriptor: int, signum: int) -> None:
        used.append("pidfd_send_signal")
        worker_sweep._syscall(worker_sweep.PIDFD_SEND_SIGNAL, descriptor, signum, 0, 0)

    monkeypatch.setattr(os, "pidfd_open", stdlib_open, raising=False)
    monkeypatch.setattr(signal, "pidfd_send_signal", stdlib_send, raising=False)
    descriptor = pidfd_open(sleeper.pid)
    try:
        pidfd_kill(descriptor)
    finally:
        os.close(descriptor)
    assert sleeper.wait(timeout=5) == -signal.SIGKILL
    assert used == ["pidfd_open", "pidfd_send_signal"]
