"""The owner's turn line and what stands behind it."""

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

from service_fixtures import remote
from test_graph import note

from anamnema.archive_models import digest
from anamnema.delivery_log import ACTION_CHANNEL, PROMPT_CHANNEL, record_delivery
from anamnema.delivery_receipt import YELLOW, paint
from anamnema.hook_session import SessionState, load_session, save_session
from anamnema.recall_hook import RecallDeployment
from anamnema.turn_cli import last_message
from anamnema.turn_line import Turn, line, owner_line


def test_the_line_counts_what_the_memory_sent_and_says_nothing_when_nothing() -> None:
    assert line(Turn()) is None
    told = line(
        Turn(notes=3, lessons=1, cards=("Elian",), held_back=2, faded=1, waiting=1, turn_tokens=90)
    )
    assert told == paint(
        "memory: 3 notes, 1 lesson, 1 card (Elian) · 90 tokens of notes this turn, 0 of 0 since "
        "the compaction · 2 held back: the budget is spent · 1 left out: faded, never used · "
        "1 search got no answer yet"
    )
    assert line(Turn(faded=2)) == paint("memory: nothing sent · 2 left out: faded, never used")


def test_each_line_counts_only_what_came_since_the_one_before(tmp_path: Path) -> None:
    path = tmp_path / "s1.recall.json"
    save_session(path, SessionState(entity_cards=("Elian",), injected=400))
    record_delivery(path, PROMPT_CHANNEL, (1, 0), ["a", "b"], ["worn"])
    record_delivery(path, ACTION_CHANNEL, (1, 0), [], lessons=["l1"])
    first = owner_line(path, (None, "aura", "s1"), (40_000, 4))
    assert first is not None
    assert first.startswith(YELLOW + "memory: 2 notes, 1 lesson, 1 card (Elian)")
    assert "100 tokens of notes this turn, 100 of 10,000" in first
    assert owner_line(path, (None, "aura", "s1"), (40_000, 4)) is None  # nothing new
    record_delivery(path, PROMPT_CHANNEL, (2, 0), ["c"])
    second = owner_line(path, (None, "aura", "s1"), (40_000, 4))
    assert second is not None
    assert second.startswith(YELLOW + "memory: 1 note ·")
    assert load_session(path).line_rows == 3


def test_a_rebuild_is_told_once_and_never_what_came_before_the_line(tmp_path: Path) -> None:
    path = tmp_path / "s1.recall.json"
    save_session(path, SessionState())
    folder = tmp_path / "finishing" / "rebuilds"
    folder.mkdir(parents=True)
    record = folder / f"{digest(['aura', 's1'])}.100.json"
    record.write_text(json.dumps({"generation": "100", "status": "running", "members": ["b1"]}))
    roots = (tmp_path / "finishing", "aura", "s1")
    assert owner_line(path, roots, (40_000, 4)) is None  # the first look tells nothing
    record.write_text(json.dumps({"generation": "100", "status": "done", "members": ["b1"]}))
    assert owner_line(path, roots, (40_000, 4)) == paint("memory: rebuild done")
    assert owner_line(path, roots, (40_000, 4)) is None


def test_turn_shows_the_notes_behind_one_message(graph: Any, tmp_path: Path) -> None:
    owner = "turn-" + uuid.uuid4().hex[:12]
    graph.put(owner, (note(owner, "a", text="The rack is in room four."),))
    state = tmp_path / "s" / "s1.recall.json"
    state.parent.mkdir()
    record_delivery(state, PROMPT_CHANNEL, (1, 0), ["a"])
    record_delivery(state, PROMPT_CHANNEL, (2, 0), [], ["a"], omitted_for_budget=["gone"])
    record_delivery(state, ACTION_CHANNEL, (2, 0), [], lessons=["l1"])
    assert [len(last_message([{"message": m} for m in (1, 2, 2)], b)) for b in (0, 1, 2)] == [
        2,
        1,
        0,
    ]
    deployment = tmp_path / "recall.json"
    deployment.write_text(
        RecallDeployment(
            instance=owner, cwd=tmp_path, config=tmp_path / "setup.json", state_dir=tmp_path / "s"
        ).model_dump_json()
    )
    args = argparse.Namespace(
        command="turn", instance=owner, session="s1", deployment=deployment, back=0
    )
    shown = remote(graph, args)
    prompt, action = shown["deliveries"]
    assert shown["message"] == 2
    assert prompt["left_out_faded"] == [{"id": "a", "text": "The rack is in room four."}]
    assert prompt["held_back_for_budget"] == [{"id": "gone", "text": ""}]
    assert action["road"] == "action"
    assert action["lessons"][0]["id"] == "l1"
    earlier = remote(graph, argparse.Namespace(**{**vars(args), "back": 1}))
    assert earlier["deliveries"][0]["brought"][0]["id"] == "a"
