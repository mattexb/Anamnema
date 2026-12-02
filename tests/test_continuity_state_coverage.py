"""The journal's guards: bounds, conflicts, foreign state, linked directories and a missing lock."""

import hashlib
import os
import sys
from pathlib import Path

import pytest

from anamnema.continuity_config import ContinuityConfig, ContinuityPolicy, continuity_policy
from anamnema.continuity_state import ContinuityState, Snapshot, StateFiles, source_text
from anamnema.setup_config import SetupError


@pytest.fixture
def policy() -> ContinuityPolicy:
    return continuity_policy()


@pytest.fixture
def files(tmp_path: Path, policy: ContinuityPolicy) -> StateFiles:
    config = ContinuityConfig(
        instance="example", state_root=tmp_path / "managed", identity_files=(tmp_path / "id.md",)
    )
    held = StateFiles(config, policy, "session-one")
    with held.locked():
        pass
    return held


def _named(policy: ContinuityPolicy, text: str) -> tuple[str, bytes]:
    data = text.encode("utf-8")
    return hashlib.sha256(data).hexdigest() + policy.blob_suffix, data


def test_a_source_replaced_while_being_read_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "identity.md"
    source.write_text("original identity", encoding="utf-8")
    replacement = tmp_path / "replacement.md"
    real_fdopen = os.fdopen

    def swapping(descriptor: int, *args: str) -> object:
        stream = real_fdopen(descriptor, *args)
        replacement.write_text("a different file", encoding="utf-8")
        os.replace(replacement, source)
        return stream

    monkeypatch.setattr(os, "fdopen", swapping)
    with pytest.raises(SetupError, match="changed while being read"):
        source_text(source, 1000)


def test_a_file_name_that_climbs_out_of_the_folder_is_refused(files: StateFiles) -> None:
    for name in ("../escape", ".", "..", "a\\b"):
        with pytest.raises(SetupError, match="unsafe managed continuity filename"):
            files.read(name, 10)


def test_content_beyond_the_bound_is_not_published(
    files: StateFiles, policy: ContinuityPolicy
) -> None:
    with pytest.raises(SetupError, match="exceeds configured bound"):
        files.blob("x" * (policy.max_content_bytes + 1))


def test_the_same_content_is_one_blob_and_a_changed_blob_is_a_conflict(
    files: StateFiles, policy: ContinuityPolicy
) -> None:
    name = files.blob("a note the assistant must read")
    assert files.blob("a note the assistant must read") == name
    files.private.save(files.folder / name, b"someone changed it")
    with pytest.raises(SetupError, match="content hash conflict"):
        files.blob("a note the assistant must read")


def test_a_state_of_another_session_or_beyond_the_bound_is_not_committed(
    files: StateFiles, policy: ContinuityPolicy
) -> None:
    continuitystate = ContinuityState(instance="example", session="session-two")
    with pytest.raises(SetupError, match="foreign continuity state"):
        files.commit(continuitystate)
    huge = ContinuityState(
        instance="example", session="session-one", failure="x" * policy.max_state_bytes
    )
    with pytest.raises(SetupError, match="state exceeds configured bound"):
        files.commit(huge)


def test_a_snapshot_whose_digest_is_wrong_is_not_spooled(files: StateFiles) -> None:
    blob = files.blob("snapshot body")
    wrong_digest_snapshot = Snapshot(blob=blob, digest="0" * 64)
    with pytest.raises(SetupError, match="spool digest conflict"):
        files.spool_snapshot(wrong_digest_snapshot)


def test_a_spool_copy_that_differs_is_a_conflict_and_a_same_copy_is_kept(
    files: StateFiles, policy: ContinuityPolicy
) -> None:
    body = "snapshot body"
    blob = files.blob(body)
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    snapshot = Snapshot(blob=blob, digest=digest)
    spool = files.folder / policy.spool_directory
    files.spool_snapshot(snapshot)
    files.spool_snapshot(snapshot)
    assert (spool / blob).read_bytes() == body.encode("utf-8")
    files.private.save(spool / blob, b"other bytes")
    with pytest.raises(SetupError, match="spool content conflict"):
        files.spool_snapshot(snapshot)


def test_staging_clears_leftover_temporary_files_of_the_spool(
    files: StateFiles, policy: ContinuityPolicy
) -> None:
    spool = files.folder / policy.spool_directory
    files.reserve_spool()
    leftover = spool / (policy.temporary_prefix + "half-written")
    files.private.save(leftover, b"partial")
    kept, _ = _named(policy, "a kept snapshot")
    files.private.save(spool / kept, b"a kept snapshot")
    files.reserve_spool()
    assert not leftover.exists()
    assert (spool / kept).exists()


def test_peek_refuses_a_linked_folder_a_foreign_journal_and_a_corrupt_one(
    files: StateFiles, policy: ContinuityPolicy, tmp_path: Path
) -> None:
    journal = files.folder / policy.state_file
    foreign = ContinuityState(instance="other", session="session-one")
    files.private.save(journal, foreign.model_dump_json().encode("utf-8"))
    with pytest.raises(SetupError, match="foreign continuity journal"):
        files.peek()
    files.private.save(journal, b"{broken")
    with pytest.raises(SetupError, match=r"inspection failed \(ValidationError\)"):
        files.peek()
    moved = tmp_path / "moved"
    files.folder.rename(moved)
    files.folder.symlink_to(moved)
    with pytest.raises(SetupError, match="cannot contain symlinks"):
        files.peek()


def test_the_spool_inventory_counts_temporaries_and_refuses_strangers(
    files: StateFiles, policy: ContinuityPolicy, tmp_path: Path
) -> None:
    assert files.spooled_names(5) == ([], False, 0)
    files.reserve_spool()
    spool = files.folder / policy.spool_directory
    name, data = _named(policy, "first")
    files.private.save(spool / name, data)
    files.private.save(spool / (policy.temporary_prefix + "x"), b"partial")
    assert files.spooled_names(5) == ([name], False, 1)
    files.private.save(spool / "notes.txt", b"not a snapshot")
    with pytest.raises(SetupError, match="unrecognized snapshot spool entry"):
        files.spooled_names(5)
    (spool / "notes.txt").unlink()
    moved = tmp_path / "moved-spool"
    spool.rename(moved)
    spool.symlink_to(moved)
    with pytest.raises(SetupError, match="cannot contain symlinks"):
        files.spooled_names(5)


def test_a_spooled_file_is_removed_only_if_it_is_the_verified_copy(
    files: StateFiles, policy: ContinuityPolicy
) -> None:
    files.reserve_spool()
    spool = files.folder / policy.spool_directory
    name, data = _named(policy, "synced snapshot")
    assert files.remove_spooled(name, data, 0) is False
    files.private.save(spool / name, data)
    held, written = files.read_spooled(name)
    with pytest.raises(SetupError, match="changed during sync"):
        files.remove_spooled(name, b"older bytes", written)
    with pytest.raises(SetupError, match="changed during sync"):
        files.remove_spooled(name, held, written + 1)
    assert (spool / name).exists()
    assert files.remove_spooled(name, held, written) is True
    assert not (spool / name).exists()


def test_a_host_without_posix_locking_is_refused(
    files: StateFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "fcntl", None)
    with pytest.raises(SetupError, match="requires a POSIX host"):
        with files.locked():
            pass
