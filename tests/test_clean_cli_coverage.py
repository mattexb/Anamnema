"""The clean command: the default subjects, a mark undone, and a pass judged by a real model."""

import argparse
import json
from pathlib import Path
from typing import Any

import pytest
from extraction_fixtures import completion
from test_note_clean import stored as stored

from anamnema.clean_cli import run_clean
from anamnema.merge_policy import merge_policy
from anamnema.retrieval_config import load_retrieval
from anamnema.setup_config import Endpoint, SetupError, load_config

CHARACTERS = load_retrieval().characters_per_token


def command(instance: str, **given: Any) -> argparse.Namespace:
    fields: dict[str, Any] = {
        "instance": instance,
        "apply": False,
        "list": False,
        "undo": None,
        "reason": None,
        "subject": ["note:old", "note:new"],
        "clean_config": None,
        "merge_config": None,
        "merge_model_file": None,
        "extraction_config": None,
        "config": None,
        "archive_config": None,
    }
    return argparse.Namespace(**{**fields, **given})


def enabled_merge(tmp_path: Path) -> Path:
    path = tmp_path / "merge.json"
    path.write_text(merge_policy().model_copy(update={"enabled": True}).model_dump_json())
    return path


def setup_file(tmp_path: Path, service: Any) -> Path:
    setup = load_config()
    services = setup.services.model_copy(
        update={"notes": Endpoint(host="127.0.0.1", port=service.port)}
    )
    path = tmp_path / "setup.json"
    path.write_text(
        setup.model_copy(update={"backend": "cpu", "services": services}).model_dump_json()
    )
    return path


def test_without_named_subjects_only_the_grown_groups_are_looked_at(stored: Any) -> None:
    instance, graph = stored
    planned = run_clean(command(instance, subject=[]), graph.store, CHARACTERS)
    assert planned["subjects"] == []
    assert planned["notes_compared"] == 0
    assert planned["applied"] is False
    assert "Nothing was changed" in planned["line"]


def test_applying_needs_the_model_that_judges_the_store_time_merge(
    stored: Any, tmp_path: Path
) -> None:
    instance, graph = stored
    args = command(instance, apply=True, merge_config=enabled_merge(tmp_path))
    with pytest.raises(SetupError, match="needs --merge-model-file"):
        run_clean(args, graph.store, CHARACTERS)
    assert graph.repeats() == []


def test_a_pass_marks_the_repeat_and_the_mark_can_be_undone(
    stored: Any, model_service: Any, tmp_path: Path
) -> None:
    instance, graph = stored
    verdicts = {"verdicts": [{"pair": "p1", "verdict": "same_claim"}]}
    model_service.chat_replies.append(completion(json.dumps(verdicts)))
    args = command(
        instance,
        apply=True,
        merge_config=enabled_merge(tmp_path),
        merge_model_file=model_service.model_file,
        config=setup_file(tmp_path, model_service),
    )
    done = run_clean(args, graph.store, CHARACTERS)
    assert done["applied"] is True
    assert done["judged"] == 1
    assert [row["note"] for row in done["merged"]] == ["new"]
    assert done["merged"][0]["repeats"] == "old"
    assert done["merged"][0]["text"]
    listed = run_clean(command(instance, list=True), graph.store, CHARACTERS)
    assert listed["marked"] == 1
    undone = run_clean(
        command(instance, undo="new", reason="  two rooms, the source says  "),
        graph.store,
        CHARACTERS,
    )
    assert undone == {"note": "new", "was_repeat_of": "old", "undone": True}
    assert run_clean(command(instance, list=True), graph.store, CHARACTERS)["marked"] == 0
