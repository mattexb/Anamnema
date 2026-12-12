"""A memory audit's corrections: applied as one batch, counted first, and put back whole."""

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from service_fixtures import remote

from anamnema.action_hook import _blocks, action_hook_policy, reach
from anamnema.memory_audit import corrections
from anamnema.setup_config import SetupError


def _setup(graph: Any, owner: str) -> None:
    s = graph.settings

    def work(tx: Any) -> None:
        tx.run(
            f"CREATE (a:{s.note_label} {{id:$a, instance:$i, note_id:'a', kind:'decision',"
            " status:'active'}),"
            f" (b:{s.note_label} {{id:$b, instance:$i, note_id:'b', kind:'rule'}}),"
            f" (c:{s.note_label} {{id:$c, instance:$i, note_id:'c', kind:'outcome'}}),"
            f" (n:{s.note_label} {{id:$d, instance:$i, note_id:'n', kind:'fact'}}),"
            f" (l:{s.lesson_label} {{id:$e, instance:$i, lesson_id:'l1', status:'reviewed'}}),"
            f" (m:{s.lesson_label} {{id:$f, instance:$i, lesson_id:'l2', status:'reviewed'}}),"
            " (a)-[:EPISODE_OF {event:'e1', route:2}]->(l), (b)-[:EPISODE_OF {event:'e2'}]->(m)",
            i=owner,
            **{key: f"{owner}-{key}" for key in "abcdef"},
        )

    graph.write(work)


def _file(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / "corrections.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n\n", encoding="utf-8")
    return path


def _args(owner: str, **given: Any) -> argparse.Namespace:
    fields = {"command": "audit", "instance": owner, "file": None, "undo": False}
    fields |= {"batch": "b1", "apply": False}
    return argparse.Namespace(**(fields | given))


def run_audit(args: argparse.Namespace, graph: Any) -> dict[str, Any]:
    """``anamnema audit`` as the command line runs it: through the service."""
    return remote(graph, args)


def _notes(graph: Any, owner: str) -> dict[str, tuple[Any, Any]]:
    rows = graph.read(
        f"MATCH (n:{graph.settings.note_label} {{instance:$i}}) "
        "RETURN n.note_id AS id, n.kind AS kind, n.status AS status",
        i=owner,
    )
    return {row["id"]: (row["kind"], row["status"]) for row in rows}


def test_every_correction_is_applied_under_its_batch_and_undone_whole(
    graph: Any, tmp_path: Path
) -> None:
    owner = "audit-" + uuid.uuid4().hex
    _setup(graph, owner)
    path = _file(
        tmp_path,
        [
            {"id": "a", "kind": "design", "was": "decision", "reason": "a proposal"},
            {"id": "c", "drop": True, "reason": "a progress line"},
            {"id": "n", "outdated_by": "a", "reason": "replaced"},
            {"id": "a", "detach": "l1", "reason": "about something else"},
            {"id": "b", "restates": True, "reason": "says the rule again"},
            {"retire_lesson": "l1", "reason": "a design, not a lesson"},
            {"wrong_lesson": "l2", "reason": "the owner reversed it"},
            {"scope_lesson": "l2", "scope": "kind_of_thing", "applies_to": "production machines"},
        ],
    )
    dry = run_audit(_args(owner, file=path), graph)
    assert dry["corrections"]["drop"] == 1 and dry["written"] == {}
    done = run_audit(_args(owner, file=path, apply=True), graph)["written"]
    assert done == {
        "dropped": 1,
        "outdated": 1,
        "detached": 1,
        "counted_once": 1,
        "relabelled": 1,
        "retired": 1,
        "marked_wrong": 1,
        "scoped": 1,
    }
    assert _notes(graph, owner) == {
        "a": ("design", "active"),
        "b": ("rule", None),
        "c": ("outcome", "dropped"),
        "n": ("fact", "outdated"),
    }
    (lesson,) = graph.read(
        f"MATCH (l:{graph.settings.lesson_label} {{instance:$i, lesson_id:'l2'}}) "
        "RETURN l {.*} AS l",
        i=owner,
    )
    assert reach(lesson["l"]) == " (applies to production machines)"
    assert lesson["l"]["wrong_reason"] == "the owner reversed it"
    assert run_audit(_args(owner, undo=True), graph)["undone"] is None
    back = run_audit(_args(owner, undo=True, apply=True), graph)["undone"]
    assert back == {
        "kinds": 1,
        "dropped": 1,
        "outdated": 1,
        "links": 1,
        "restated": 1,
        "lessons": 1,
        "wrong": 1,
        "scopes": 1,
    }
    assert _notes(graph, owner) == {
        "a": ("decision", "active"),
        "b": ("rule", None),
        "c": ("outcome", "active"),
        "n": ("fact", "active"),
    }
    (link,) = graph.read(
        f"MATCH (:{graph.settings.note_label} {{instance:$i, note_id:'a'}})-[r:EPISODE_OF]->() "
        "RETURN r.route AS route, r.event AS event",
        i=owner,
    )
    assert link == {"route": 2, "event": "e1"}


def test_a_line_that_is_no_correction_stops_the_file(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match="not a correction"):
        corrections(_file(tmp_path, [{"id": "a", "kind": "musing", "was": "x", "reason": "r"}]))
    with pytest.raises(SetupError, match="not a correction"):
        corrections(_file(tmp_path, [{"scope_lesson": "l1", "scope": "everywhere"}]))


def test_a_general_rule_names_no_reach() -> None:
    assert reach({"scope": "general", "applies_to": "anything"}) == ""
    assert reach({"scope": "project", "applies_to": "a client project"}) == (
        " (in project a client project)"
    )


def test_a_wrong_rule_is_delivered_as_wrong_with_why() -> None:
    lesson = {
        "id": "l2",
        "statement": "Silence an alarm of a machine switched off on purpose.",
        "severity": "normal",
        "wrong_reason": "the owner reversed it",
        "scope": "kind_of_thing",
        "applies_to": "monitored hosts",
        "routes": [],
    }
    shown: list[str] = []
    block = _blocks([lesson], "", action_hook_policy(), shown)
    assert "- [WRONG rule, kept as a warning: the owner reversed it] Silence" in block
    assert "(applies to monitored hosts) [l2]" in block
