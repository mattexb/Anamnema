"""Worker transport: stdin handling, a stalled pipe, an unreaped child and bad registrations."""

import os
import sys
from pathlib import Path

import pytest

from anamnema import snapshot_worker
from anamnema.native_commands import NativeCommandPolicy, NativeRunner
from anamnema.setup_config import SetupError
from anamnema.snapshot_worker import run_worker

ECHO = [sys.executable, "-c", "import sys; sys.stdout.write(sys.stdin.read())"]


@pytest.fixture
def worker(tmp_path: Path) -> NativeRunner:
    return NativeRunner(
        tmp_path,
        NativeCommandPolicy(
            max_input_bytes=1_000_000,
            max_output_bytes=1024,
            read_chunk_bytes=64,
            timeout_seconds=5.0,
        ),
    )


def test_a_record_needs_the_registry_that_issued_it(worker: NativeRunner, tmp_path: Path) -> None:
    with pytest.raises(SetupError, match="requires its explicit registry"):
        run_worker(ECHO, worker, worker.policy, record=tmp_path / "record.json")


def test_input_text_is_fed_to_the_worker_in_chunks(worker: NativeRunner) -> None:
    text = "line of synthetic input\n" * 40
    assert (
        run_worker(ECHO, worker, worker.policy, input_text=text, input_limit=10_000) == text.strip()
    )


def test_empty_input_closes_the_pipe_so_the_worker_sees_the_end(worker: NativeRunner) -> None:
    assert run_worker(ECHO, worker, worker.policy, input_text="", input_limit=10) == ""


def test_input_needs_an_explicit_positive_bound(worker: NativeRunner) -> None:
    with pytest.raises(SetupError, match="explicit positive byte limit"):
        run_worker(ECHO, worker, worker.policy, input_text="x")
    with pytest.raises(SetupError, match="explicit positive byte limit"):
        run_worker(ECHO, worker, worker.policy, input_text="x", input_limit=0)


def test_input_that_is_not_text_or_is_over_the_bound_never_starts_the_worker(
    worker: NativeRunner,
) -> None:
    with pytest.raises(SetupError, match="not valid UTF-8"):
        run_worker(ECHO, worker, worker.policy, input_text="a\ud800b", input_limit=100)
    with pytest.raises(SetupError, match="exceeds configured byte bound"):
        run_worker(ECHO, worker, worker.policy, input_text="x" * 101, input_limit=100)


def test_a_full_pipe_is_retried_and_a_pipe_that_takes_nothing_is_refused(
    worker: NativeRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = os.write
    attempts: list[int] = []

    def stalled_once(descriptor: int, data: bytes) -> int:
        if data.startswith(b"MARK") and not attempts:
            attempts.append(1)
            raise BlockingIOError
        return real(descriptor, data)

    monkeypatch.setattr(snapshot_worker.os, "write", stalled_once)
    text = "MARK" + "x" * 200
    assert run_worker(ECHO, worker, worker.policy, input_text=text, input_limit=1000) == text
    assert attempts == [1]

    def takes_nothing(descriptor: int, data: bytes) -> int:
        return 0 if data.startswith(b"MARK") else real(descriptor, data)

    monkeypatch.setattr(snapshot_worker.os, "write", takes_nothing)
    with pytest.raises(SetupError, match="made no progress"):
        run_worker(ECHO, worker, worker.policy, input_text=text, input_limit=1000)


def test_a_worker_that_closes_its_pipes_and_lingers_hits_the_deadline(tmp_path: Path) -> None:
    quick = NativeRunner(
        tmp_path,
        NativeCommandPolicy(
            max_input_bytes=100, max_output_bytes=1024, read_chunk_bytes=64, timeout_seconds=1.0
        ),
    )
    lingering = [sys.executable, "-c", "import os, time; os.close(1); os.close(2); time.sleep(30)"]
    with pytest.raises(SetupError, match=r"transport failed \(TimeoutExpired\)"):
        run_worker(lingering, quick, quick.policy)


def test_output_over_the_bound_stops_a_worker_that_has_not_read_all_its_input(
    worker: NativeRunner,
) -> None:
    noisy = [
        sys.executable,
        "-c",
        "import sys, time; sys.stdout.write('o' * 2000); sys.stdout.flush(); time.sleep(30)",
    ]
    with pytest.raises(SetupError, match="output exceeds configured bound"):
        run_worker(noisy, worker, worker.policy, input_text="y" * 500_000, input_limit=1_000_000)
