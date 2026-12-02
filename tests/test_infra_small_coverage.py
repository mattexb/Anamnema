"""Small infrastructure guards: prepared-input checks, delivery log, launcher, private files."""

import ctypes
import hashlib
import json
import os
import runpy
import signal
import sys
from pathlib import Path

import pytest

from anamnema.batch_input import input_digest
from anamnema.batch_models import batch_policy
from anamnema.continuity_config import continuity_policy
from anamnema.delivery_log import PROMPT_CHANNEL, delivery_path, record_delivery, turn_notes
from anamnema.private_files import PrivateFiles
from anamnema.setup_config import SetupError
from anamnema.worker_launcher import PARENT_REFUSED, PR_SET_PDEATHSIG, die_with_parent
from anamnema.worker_registry import RegistryConfig, load, register, save


def test_a_file_that_does_not_exist_is_unavailable(tmp_path: Path) -> None:
    digest_policy = batch_policy()
    with pytest.raises(SetupError, match="unavailable"):
        input_digest(tmp_path / "absent.jsonl", digest_policy)


def test_a_file_reporting_no_size_but_streaming_past_the_limit_is_refused() -> None:
    own_status = Path(f"/proc/{os.getpid()}/status")
    small = batch_policy().model_copy(update={"max_input_bytes": 16, "read_chunk_bytes": 8})
    assert own_status.stat().st_size == 0
    with pytest.raises(SetupError, match="exceeds configured byte limit"):
        input_digest(own_status, small)


def test_a_file_modified_while_it_is_hashed_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "prepared.jsonl"
    path.write_bytes(b'{"a": 1}\n')

    real_sha256 = hashlib.sha256

    class Meddling:
        def __init__(self) -> None:
            self.inner = real_sha256()
            self.meddled = False

        def update(self, data: bytes) -> None:
            self.inner.update(data)
            if not self.meddled:
                self.meddled = True
                with path.open("ab") as handle:
                    handle.write(b'{"b": 2}\n')

        def hexdigest(self) -> str:
            return self.inner.hexdigest()

    monkeypatch.setattr("anamnema.batch_input.hashlib.sha256", Meddling)
    digest_policy = batch_policy()
    with pytest.raises(SetupError, match="changed during verification"):
        input_digest(path, digest_policy)


def test_the_delivery_log_skips_damaged_rows_and_other_messages(tmp_path: Path) -> None:
    state = tmp_path / "abc.recall.json"
    record_delivery(state, PROMPT_CHANNEL, (3, 1), ["note-a", "note-b"])
    record_delivery(state, PROMPT_CHANNEL, (3, 1), ["note-b", "note-c"])
    record_delivery(state, PROMPT_CHANNEL, (4, 1), ["other-message"])
    record_delivery(state, PROMPT_CHANNEL, (3, 2), ["other-window"])
    record_delivery(state, "action", (3, 1), ["wrong-channel"])
    with delivery_path(state).open("a", encoding="utf-8") as handle:
        handle.write("{this is not json\n")
        handle.write(json.dumps(["a", "list", "not", "a", "row"]) + "\n")
    assert turn_notes(state, 3, 1) == ["note-a", "note-b", "note-c"]
    assert turn_notes(tmp_path / "none.recall.json", 3, 1) == []


def test_the_death_signal_request_is_accepted_by_the_kernel() -> None:
    try:
        assert die_with_parent() is True
    finally:
        ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, 0, 0, 0, 0)
    assert signal.SIGKILL == 9


def test_running_the_launcher_as_a_program_refuses_a_parent_that_is_not_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, "anamnema.worker_launcher")
    monkeypatch.setattr(
        sys,
        "argv",
        ["launcher", "--record", "/nonexistent", "--parent-pid", "2147483646"]
        + ["--parent-start", "1", "--", "/bin/true"],
    )
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("anamnema.worker_launcher", run_name="__main__")
    assert exit_info.value.code == PARENT_REFUSED


def test_a_launch_record_that_is_not_an_object_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "inputs"
    root.mkdir()
    config = RegistryConfig(records_dir=tmp_path / "records", folder_roots=(root,))
    record = register(config, [])
    save(record, {"uid": os.getuid()}, 1000)
    assert load(record, 1000) == {"uid": os.getuid()}
    descriptor = os.open(record, os.O_WRONLY | os.O_TRUNC)
    os.write(descriptor, b"[1, 2]")
    os.close(descriptor)
    with pytest.raises(SetupError, match="malformed"):
        load(record, 1000)


@pytest.fixture
def private(tmp_path: Path):
    policy = continuity_policy()
    files = PrivateFiles(policy.directory_mode, policy.file_mode, policy.temporary_prefix)
    root = tmp_path / "owned"
    files.directory(root)
    return files, root


def test_a_directory_below_a_symlink_is_never_adopted(private, tmp_path: Path) -> None:
    files, root = private
    link = tmp_path / "link"
    link.symlink_to(root, target_is_directory=True)
    with pytest.raises(SetupError, match="symlinks"):
        files.existing_directory(link / "inner")


def test_locking_needs_a_posix_host(private, monkeypatch: pytest.MonkeyPatch) -> None:
    files, root = private
    monkeypatch.setitem(sys.modules, "fcntl", None)
    with pytest.raises(SetupError, match="POSIX"), files.locked(root / "lock"):
        pytest.fail("the lock must not be granted")


def test_temporary_recovery_stops_at_its_bound(private) -> None:
    files, root = private
    for index in range(3):
        files.save(root / f"{files.temporary_prefix}{index}", b"leftover")
    with pytest.raises(SetupError, match="recovery bound"):
        files.cleanup_temporary(root, 2)
    files.cleanup_temporary(root, 3)
    assert list(root.iterdir()) == []
