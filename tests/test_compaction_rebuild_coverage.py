"""Compaction rebuild: no briefing stage, and a job that belongs to another user."""

from pathlib import Path

from test_compaction_rebuild import _nightly
from test_nightly import _config

from anamnema import compaction_rebuild
from anamnema.compaction_rebuild import DONE, RUNNING, begin, lines, read_record, start

INIT_PID = 1


def test_without_a_briefing_stage_nothing_is_recorded_or_started(tmp_path: Path) -> None:
    config = _config(tmp_path, "aurum")
    assert config.briefings is None
    assert begin(config, "s1", "100") is None
    config_path = tmp_path / "nightly.json"
    config_path.write_text(config.model_dump_json(), encoding="utf-8")
    transcript = tmp_path / "t.jsonl"
    transcript.write_text("x" * 9, encoding="utf-8")
    assert start(config_path, "s1", transcript) is False
    assert not config.state_directory.exists()


def test_a_job_owned_by_another_user_still_counts_as_running(tmp_path: Path) -> None:
    config = _nightly(tmp_path, "aurum")
    begin(config, "s1", "100")
    path = compaction_rebuild.record_path(config.state_directory, "aurum", "s1", "100")
    compaction_rebuild.update(path, pid=INIT_PID)
    told = lines(config.state_directory, "aurum", "s1")
    assert len(told) == 1
    assert "b1, b2" in told[0]
    assert read_record(path)["status"] == RUNNING


def test_a_finished_rebuild_that_left_nothing_unchanged_has_nothing_to_tell(
    tmp_path: Path,
) -> None:
    config = _nightly(tmp_path, "aurum")
    begin(config, "s1", "100")
    path = compaction_rebuild.record_path(config.state_directory, "aurum", "s1", "100")
    compaction_rebuild.update(path, status=DONE, unchanged=[])
    assert lines(config.state_directory, "aurum", "s1") == []
    compaction_rebuild.update(path, unchanged=["b1"])
    told = lines(config.state_directory, "aurum", "s1")
    assert len(told) == 1
    assert "b1 were not rebuilt" in told[0]
    assert lines(config.state_directory, "aurum", "s1") == []
