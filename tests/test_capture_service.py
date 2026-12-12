"""``capture --apply`` through ``anamnema serve`` alone, the client unable to reach the graph or
the archive: marks archived and stored once; a capture cut short after a note is put, or between
two marks, finished by ``--finish`` into exactly the graph one uninterrupted capture makes, its
provenance and topic membership included; two captures at once store once; a mark naming
another assistant is refused before anything is reserved."""

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from test_archive_records import client, isolated
from test_marked_capture import record
from test_memory_workflow import _cli_options
from test_memory_workflow import memory_workflow as memory_workflow
from test_native_judge import judge as judge
from test_native_judge import reply, success

from anamnema import transcript_client
from anamnema.archive_models import Record
from anamnema.card_graph import CardGraph
from anamnema.card_growth import CardGrowth
from anamnema.card_policy import card_policy
from anamnema.cli import main
from anamnema.graph_store import GraphStore
from anamnema.graph_topics import GraphTopics
from anamnema.memory_client import NoRecord, Write
from anamnema.setup_config import SetupError

__all__ = ["judge", "memory_workflow"]

TEXT = "- mistake: Check before claiming.\nlearned_lesson: Verify original sources."


@pytest.fixture
def served(memory_workflow: Any, tmp_path: Path) -> tuple[str, list[str], GraphStore]:
    owner, _, engine, encoder, _, _, _, archive = memory_workflow
    options = _cli_options(owner, engine, encoder, archive, tmp_path, typed=True)
    return owner, isolated(options, tmp_path), engine.store


def capture(served: Any, tmp_path: Path, session: str, *extra: str) -> int:
    owner, options, _ = served
    path = tmp_path / f"{session}.jsonl"
    source = record(TEXT, instance=owner, sessionId=session)
    path.write_text(json.dumps(source.source) + "\n", encoding="utf-8")
    argv = ["capture", *options, "--file", str(path), "--session", session, "--whole"]
    return main([*argv, "--apply", "--journal-dir", str(tmp_path / "journal"), *extra])


def graph_state(store: GraphStore, owner: str, session: str) -> list[dict[str, Any]]:
    """The capture's notes as content, provenance and topic membership, ids left out so two
    captures of the same words in two sessions compare equal."""
    s = store.settings
    rows = store.read(
        f"MATCH (n:{s.note_label} {{instance:$owner, session:$session}}) "
        f"OPTIONAL MATCH (n)-[:IN_GROUP]->(g:{s.group_label}) "
        "WITH n, collect(g.kind) AS groups "
        "RETURN n.kind AS kind, n.text AS text, n.run AS run, n.status AS status, "
        "coalesce(n.placement_pending, false) AS pending, n.capture_origin AS origin, "
        "n.lesson_of IS NOT NULL AS names, groups",
        owner=owner,
        session=session,
    )
    found = []
    for row in rows:
        origin = json.loads(row["origin"])
        # The record and the failure it names are ids of this session: kept as whether set.
        kept = {k: v for k, v in origin.items() if k not in ("source_id", "lesson_of")}
        found.append({**dict(row), "origin": kept, "groups": sorted(row["groups"])})
    return sorted(found, key=lambda note: note["origin"]["index"])


def test_a_capture_goes_through_the_service_alone_and_once(
    served: Any, tmp_path: Path, capsys: Any
) -> None:
    owner, _, store = served
    assert capture(served, tmp_path, "s-plain") == 0
    first = json.loads(capsys.readouterr().out)
    assert first["status"] == "complete" and first["inserted"] == 2 and first["sources_verified"]
    assert capture(served, tmp_path, "s-plain") == 0
    again = json.loads(capsys.readouterr().out)
    assert again["note_ids"] == first["note_ids"] and again["graph_written"] is False
    states = graph_state(store, owner, "s-plain")
    assert [s["kind"] for s in states] == ["failure", "principle"] and states[1]["names"]


@pytest.mark.parametrize("cut", ["after-put", "between-marks"])
def test_a_capture_cut_short_is_finished_into_one_uninterrupted_capture(
    served: Any, tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch, cut: str
) -> None:
    owner, _, store = served
    assert capture(served, tmp_path, "s-whole") == 0
    capsys.readouterr()
    whole = graph_state(store, owner, "s-whole")
    with monkeypatch.context() as patch:
        calls = {"put": 0}
        real_put, real_place = GraphStore.put, GraphTopics.place

        def put(self: GraphStore, *given: Any, **how: Any) -> Any:
            calls["put"] += 1
            if cut == "between-marks" and calls["put"] == 2:
                raise SetupError("the service stopped between two marks")
            return real_put(self, *given, **how)

        def place(self: GraphTopics, *given: Any, **how: Any) -> Any:
            if cut == "after-put":
                raise SetupError("the service stopped after the note was put")
            return real_place(self, *given, **how)

        patch.setattr(GraphStore, "put", put)
        patch.setattr(GraphTopics, "place", place)
        assert capture(served, tmp_path, "s-cut") == 2
    held = json.loads(capsys.readouterr().out)
    assert [h["held"] for h in held["held"]] == ["accepted"] and not held["sources_verified"]
    assert capture(served, tmp_path, "s-cut") == 2  # a plain rerun never forces it
    capsys.readouterr()
    assert capture(served, tmp_path, "s-cut", "--finish") == 0
    assert json.loads(capsys.readouterr().out)["status"] == "complete"
    assert graph_state(store, owner, "s-cut") == whole


def test_two_captures_of_the_same_transcript_at_once_store_it_once(
    served: Any, tmp_path: Path, capsys: Any
) -> None:
    owner, _, store = served
    codes: list[int] = []
    threads = [
        threading.Thread(target=lambda: codes.append(capture(served, tmp_path, "s-twins")))
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    capsys.readouterr()
    assert sorted(codes) in ([0, 0], [0, 2])
    assert capture(served, tmp_path, "s-twins", "--finish") == 0
    assert len(graph_state(store, owner, "s-twins")) == 2


def test_a_mark_naming_another_assistant_is_refused_before_anything_is_reserved(
    served: Any,
) -> None:
    _, options, _ = served
    remote = client(options)
    foreign = {
        "marks": [
            {
                "instance": "another-assistant",
                "session": "s-foreign",
                "substrate": "claude",
                "source_id": "0" * 64,
                "timestamp": "2026-01-01T10:00:00Z",
                "index": 0,
                "marker": "mistake",
                "text": "Not mine.",
                "entity": "",
            }
        ]
    }
    path = remote.service.capture_path
    with pytest.raises(SetupError, match="403"):
        remote.write(path, foreign, Write("foreign2"))
    with pytest.raises(NoRecord):
        remote.write(path, foreign, Write("foreign2", resolve=True))


PROMPT = {"type": "user", "message": {"role": "user", "content": "The office host runs Debian 13."}}
FACT = "fact(Office Host): The office host runs Debian 13."


def grown(memory_workflow: Any, judge: Any, tmp_path: Path, with_judge: bool) -> Any:
    owner, _, engine, encoder, _, _, _, archive = memory_workflow
    deployment = tmp_path / "growth-judge.json"
    deployment.write_text(judge.config.model_dump_json(), encoding="utf-8")
    serve = ("--growth-judge-config", str(deployment)) if with_judge else ()
    options = _cli_options(owner, engine, encoder, archive, tmp_path, typed=True, serve_args=serve)
    path = tmp_path / "grown.jsonl"
    asked = {**PROMPT, "sessionId": "s-grow", "timestamp": "2026-01-01T09:59:00Z", "uuid": "u1"}
    said = record(FACT, instance=owner, sessionId="s-grow").source
    path.write_text(json.dumps(asked) + "\n" + json.dumps(said) + "\n", encoding="utf-8")
    argv = ["capture", *isolated(options, tmp_path), "--file", str(path), "--session", "s-grow"]
    argv += ["--whole", "--apply", "--journal-dir", str(tmp_path / "journal")]
    return owner, engine.store, [*argv, "--growth-judge-config", str(deployment)]


def card_lines(store: GraphStore, owner: str) -> list[str]:
    shown = CardGraph(store, card_policy()).mention_card(owner, "Office Host") or []
    return [str(line["text"]) for line in shown if line["text"] == FACT.split(": ", 1)[1]]


def judged(judge: Any) -> bool:
    marker = judge.config.cwd / "args.json"
    found = marker.exists()
    if found:
        marker.unlink()
    return found


def test_card_growth_runs_on_the_service_judge_and_resumes_without_judging_again(
    memory_workflow: Any,
    judge: Any,
    tmp_path: Path,
    capsys: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, store, argv = grown(memory_workflow, judge, tmp_path, with_judge=True)
    reply(
        judge,
        success(structured_output={"marks": [{"mark": "m1", "said": True, "kind": "machine"}]}),
    )
    with monkeypatch.context() as patch:

        def dies(*_: Any) -> Any:
            raise SetupError("the service stopped after the judge answered")

        patch.setattr(CardGrowth, "settle", dies)
        assert main(argv) == 2
    held = json.loads(capsys.readouterr().out)
    assert held["inserted"] == 1 and held["card_growth"]["held"][0]["held"] == "accepted"
    assert judged(judge) and card_lines(store, owner) == []
    assert main([*argv, "--finish"]) == 0
    done = json.loads(capsys.readouterr().out)
    assert done["card_growth"]["status"] == "complete" and not judged(judge)
    assert [o["outcome"] for o in done["card_growth"]["outcomes"]] == ["joined"]
    assert len(card_lines(store, owner)) == 1


def test_a_turn_whose_cards_changed_after_the_judge_is_stale_not_applied(
    memory_workflow: Any,
    judge: Any,
    tmp_path: Path,
    capsys: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The saved answer judged a card that did not exist; the card is made before the finish,
    so the answer no longer fits its claims: the turn is reported stale and nothing is joined."""
    owner, store, argv = grown(memory_workflow, judge, tmp_path, with_judge=True)
    reply(
        judge,
        success(structured_output={"marks": [{"mark": "m1", "said": True, "kind": "machine"}]}),
    )
    with monkeypatch.context() as patch:

        def dies(*_: Any) -> Any:
            raise SetupError("the service stopped after the judge answered")

        patch.setattr(CardGrowth, "settle", dies)
        assert main(argv) == 2
    capsys.readouterr()
    assert judged(judge)
    CardGraph(store, card_policy()).create(owner, "Office Host", "machine", "made meanwhile")
    assert main([*argv, "--finish"]) == 2
    done = json.loads(capsys.readouterr().out)
    growth = done["card_growth"]
    assert growth["status"] == "partial" and not judged(judge)
    assert growth["held"][0]["held"] == "stale" and growth["outcomes"] == []
    assert card_lines(store, owner) == []


def test_growth_asked_of_a_service_without_its_judge_is_reported_not_dropped(
    memory_workflow: Any, judge: Any, tmp_path: Path, capsys: Any
) -> None:
    owner, store, argv = grown(memory_workflow, judge, tmp_path, with_judge=False)
    assert main(argv) == 2
    done = json.loads(capsys.readouterr().out)
    assert done["inserted"] == 1 and done["status"] == "partial"
    step = done["card_growth"]["held"][0]
    assert step["held"] == "refused" and "no model" in step["reason"]
    assert card_lines(store, owner) == []


def test_a_turn_the_archive_does_not_show_is_refused(
    memory_workflow: Any, judge: Any, tmp_path: Path, capsys: Any
) -> None:
    """A span that does not open at an owner prompt is refused before the judge is asked."""
    owner, _, argv = grown(memory_workflow, judge, tmp_path, with_judge=True)
    reply(judge, success(structured_output={"marks": [{"mark": "m1", "said": True}]}))
    assert main(argv) == 0
    done = json.loads(capsys.readouterr().out)
    assert done["card_growth"]["status"] == "complete" and judged(judge)
    remote = client(argv[argv.index("--instance") : argv.index("--file")])
    source = record(FACT, instance=owner, sessionId="s-grow").source
    said = Record(owner, "claude", "s-grow", "conversation", str(source["timestamp"]), 2, source)
    mark = {
        "instance": owner,
        "session": "s-grow",
        "substrate": "claude",
        "source_id": said.identity,
        "timestamp": said.timestamp,
        "index": 0,
        "marker": "fact",
        "text": "The office host runs Debian 13.",
        "entity": "Office Host",
    }
    forged = {"turns": [{"span": [said.identity], "marks": [mark]}]}
    with pytest.raises(SetupError, match="do not show this turn"):
        remote.write(remote.service.capture_growth_path, forged, Write("forged1"))
    assert not judged(judge)


def test_a_turn_with_nothing_to_judge_asks_nothing_and_a_foreign_mark_is_refused(
    memory_workflow: Any,
    judge: Any,
    tmp_path: Path,
    capsys: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn whose marks growth does not take asks the judge nothing and applies nothing. A turn
    with a mark of another assistant is refused."""
    owner, store, argv = grown(memory_workflow, judge, tmp_path, with_judge=True)
    reply(
        judge,
        success(structured_output={"marks": [{"mark": "m1", "said": True, "kind": "machine"}]}),
    )
    bodies: list[dict[str, Any]] = []
    real = transcript_client.send_part

    def spy(remote: Any, route: Any, body: Any, request_id: str, finish: bool) -> Any:
        if "turns" in body:
            bodies.append(body)
        return real(remote, route, body, request_id, finish)

    monkeypatch.setattr(transcript_client, "send_part", spy)
    assert main(argv) == 0
    capsys.readouterr()
    assert judged(judge) and len(card_lines(store, owner)) == 1
    remote = client(argv[argv.index("--instance") : argv.index("--file")])
    path = remote.service.capture_growth_path
    turn = bodies[0]["turns"][0]
    # The same turn with its mark of a kind growth does not take: nothing reaches the judge.
    plain = {"turns": [{**turn, "marks": [{**turn["marks"][0], "marker": "mistake"}]}]}
    again = remote.write(path, plain, Write("growagain1"))
    assert again["outcomes"] == [] and again["status"] == "complete"
    assert not judged(judge) and len(card_lines(store, owner)) == 1
    foreign = {"turns": [{**turn, "marks": [{**turn["marks"][0], "instance": "someone-else"}]}]}
    with pytest.raises(SetupError, match="403"):
        remote.write(path, foreign, Write("growforeign1"))
