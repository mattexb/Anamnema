"""Capture preparation, storage and card growth: refusals before any service is opened."""

import argparse
import json
import stat
from pathlib import Path
from typing import Any

import pytest
from test_marked_capture import record
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema.capture_cli import add_capture_arguments, card_grower, prepare_capture
from anamnema.capture_selection import CaptureSelection
from anamnema.marked_capture import capture_policy
from anamnema.memory_config import load_memory
from anamnema.setup_config import SetupError

__all__ = ["memory_workflow"]


def transcript(folder: Path, instance: str, *rows: Any) -> Path:
    path = folder / "session.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(record(text, instance=instance, **extra).source) for text, extra in rows
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def arguments(path: Path, instance: str, *words: str, **more: Any) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_capture_arguments(parser)
    found = parser.parse_args(["--file", str(path), "--session", "session-one", *words])
    found.instance = instance
    for name in ("speech_config", "memory_config", "archive_config", "cards_config"):
        setattr(found, name, None)
    for name, value in more.items():
        setattr(found, name, value)
    return found


def test_a_capture_text_bound_above_the_graph_bound_is_refused(tmp_path: Path):
    path = transcript(tmp_path, "fixture", ("fact: A line.", {}))
    wide = capture_policy().model_copy(
        update={"max_text_characters": load_memory().max_note_characters + 1}
    )
    config = tmp_path / "capture.json"
    config.write_text(wide.model_dump_json(), encoding="utf-8")
    oversized_text_args = arguments(path, "fixture", "--capture-config", str(config))
    with pytest.raises(SetupError, match="capture text bound exceeds graph bound"):
        prepare_capture(oversized_text_args)


def test_a_pinned_selection_is_valid_owned_and_never_mixed_with_a_moving_mode(tmp_path: Path):
    path = transcript(tmp_path, "fixture", ("fact: A line.", {}))
    base = arguments(path, "fixture")
    namespace = argparse.Namespace(**{**vars(base), "selection": "{}", "whole": True})
    with pytest.raises(SetupError, match="cannot mix with moving selection modes"):
        prepare_capture(namespace)
    malformed_selection_args = argparse.Namespace(**{**vars(base), "selection": "{not json"})
    with pytest.raises(SetupError, match="invalid pinned capture selection"):
        prepare_capture(malformed_selection_args)
    foreign = CaptureSelection(
        instance="another",
        session="session-one",
        transcript=path,
        mode="turn",
        start=None,
        end=None,
    )
    foreign_selection_args = argparse.Namespace(
        **{**vars(base), "selection": foreign.model_dump_json()}
    )
    with pytest.raises(SetupError, match="belongs to another assistant/session"):
        prepare_capture(foreign_selection_args)


def judge_config(folder: Path) -> Path:
    executable = folder / "judge-tool"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(stat.S_IRWXU)
    path = folder / "judge.json"
    path.write_text(
        json.dumps({"executable": str(executable), "cwd": str(folder), "model": "fixture-model"}),
        encoding="utf-8",
    )
    return path


def test_card_growth_needs_a_judge_and_refuses_one_it_cannot_read(tmp_path: Path):
    """The growth judge ``serve --growth-judge-config`` names: none without one, and a file
    that cannot be read or validated is refused, never taken as no judge."""
    path = transcript(tmp_path, "fixture", ("fact: A fact.", {}))
    args = arguments(path, "fixture", growth_config=None)
    assert card_grower(args, None) is None
    assert card_grower(args, judge_config(tmp_path)) is not None
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    for config in (tmp_path / "absent.json", broken):
        with pytest.raises(SetupError, match="growth judge configuration cannot be read"):
            card_grower(args, config)
