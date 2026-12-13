"""The background finishing run of an advice ``remember``: where its answer goes, how many logs
stay, and what a run that cannot start says."""

import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from anamnema import remember_background


def test_the_logs_stay_private_in_the_state_home_and_only_the_newest_are_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(remember_background.process_start, "start", Mock())
    folder = remember_background.log_folder()
    folder.mkdir(parents=True)
    for number in range(remember_background.KEPT + 3):
        old = folder / f"old-{number}.log"
        old.write_text("{}")
        os.utime(old, (number, number))
    answer = remember_background.start("req-new")
    logs = sorted(path.name for path in folder.glob("*.log"))
    assert len(logs) == remember_background.KEPT
    assert "req-new.log" in logs and "old-0.log" not in logs and "old-3.log" not in logs
    assert "old-4.log" in logs
    assert Path(answer["log"]).parent == folder
    assert folder.is_relative_to(Path(os.environ["XDG_STATE_HOME"]))


def test_a_run_that_cannot_start_says_how_to_finish_by_hand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refused = Mock(side_effect=OSError("no such interpreter"))
    monkeypatch.setattr(remember_background.process_start, "start", refused)
    answer = remember_background.start("req-1")
    assert answer == {
        "state": "not_started",
        "why": "no such interpreter",
        "next": "run the same command with --request-id req-1 --finish",
    }
