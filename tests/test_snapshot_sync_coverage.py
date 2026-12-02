"""Snapshot sync refuses a mismatched policy and tolerates spool files that vanish."""

import pytest
from test_continuity import continuity as continuity
from test_snapshot_sync import queued, sync_for
from test_snapshot_sync import snapshots as snapshots

from anamnema.continuity_state import StateFiles
from anamnema.setup_config import SetupError
from anamnema.snapshot_archive import snapshot_archive_policy


def test_apply_refuses_an_archive_with_a_different_policy(continuity, snapshots):
    queued(continuity)
    other = snapshot_archive_policy().model_copy(update={"batch_size": 7})
    foreign_policy_sync = sync_for(continuity, other)
    with pytest.raises(SetupError, match="policies differ"):
        foreign_policy_sync.apply(snapshots)


def test_spool_entry_that_vanished_before_its_turn_is_counted_not_archived(
    continuity, snapshots, monkeypatch
):
    target = queued(continuity)
    listed = StateFiles.spooled_names

    def with_ghost(self, limit):
        names, more, temporary = listed(self, limit)
        return ["ghost-never-written.md", *names], more, temporary

    monkeypatch.setattr(StateFiles, "spooled_names", with_ghost)
    report = sync_for(continuity).apply(snapshots)
    assert report["already_removed"] == 1
    assert report["verified"] == report["removed"] == 1
    assert not target.exists()


def test_spool_file_replaced_after_verification_counts_as_already_removed(
    continuity, snapshots, monkeypatch
):
    target = queued(continuity)
    monkeypatch.setattr(StateFiles, "remove_spooled", lambda self, name, data, written: False)
    report = sync_for(continuity).apply(snapshots)
    assert report["verified"] == 1
    assert report["removed"] == 0
    assert report["already_removed"] == 1
    assert target.is_file()
