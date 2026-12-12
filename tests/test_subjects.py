"""A subject in words as a briefing."""

import argparse
import uuid
from pathlib import Path
from typing import Any

import pytest
from test_briefing_builder import answer
from test_briefing_builder import briefing as briefing
from test_graph import note
from test_memory_workflow import memory_workflow as memory_workflow
from test_native_judge import judge as judge
from test_native_judge import reply, success

from anamnema import brief_ask_cli
from anamnema.briefing_select import brief_selector
from anamnema.graph_store import query
from anamnema.hook_session import SessionState, save_session, state_path
from anamnema.recall_hook import RecallDeployment
from anamnema.search_services import CPUEncoder
from anamnema.subject_log import (
    COVERED,
    EXPOSURE,
    NOTHING_STORED,
    ON_PAGE,
    REQUEST,
    Held,
    counts,
    covered_by,
    log,
    on_page,
    subject_policy,
)
from anamnema.subjects import Resolved, resolve

NEAR = (1.0, 0.0, 0.0, 0.0)
FAR = (0.0, 0.0, 1.0, 0.0)


def _held(**changes: Any) -> Held:
    values: dict[str, Any] = {
        "name": "b1",
        "question": "retention",
        "status": "ready",
        "cited": ("n1", "n2"),
        "judged": ("n3",),
        "pages": (("n4",),),
        "unread": (),
        "selected": ("n1", "n2", "n3", "n4"),
        "parent": "",
    }
    return Held(**{**values, **changes})


def test_the_coverage_guard_and_the_stored_page() -> None:
    held = [_held()]
    assert covered_by(held, ["n1", "n3"]) == held[0]  # cited or judged off subject, one cited
    assert covered_by(held, ["n3"]) is None  # judged alone cites none of them
    assert covered_by([_held(status="partial")], ["n1"]) is None
    assert covered_by(held, ["n1", "n9"]) is None
    assert on_page(held, ["n1", "n4"]) == (held[0], 2)
    assert on_page(held, ["n1", "n9"]) is None


def test_the_log_counts_what_was_asked(tmp_path: Path) -> None:
    path = tmp_path / "s1.subjects.jsonl"
    log(path, EXPOSURE, 1)
    log(path, EXPOSURE, 6)
    log(path, REQUEST, 6, subject="a", under="", outcome=NOTHING_STORED)
    log(path, REQUEST, 7, subject="b", under="b1", outcome=COVERED)
    found = counts(path)
    assert found["exposures"] == 2
    assert found["requests"] == 2
    assert found["requests_nothing_stored"] == 1
    assert found["requests_covered"] == 1
    assert found["requests_narrower"] == 1
    assert found["no_request_exposures"] == 1
    assert found["requests_without_exposure"] == 1
    assert counts(tmp_path / "none.jsonl")["requests"] == 0


def test_a_subject_resolves_to_its_close_notes_and_their_topic_group(graph: Any) -> None:
    owner = "subject-" + uuid.uuid4().hex[:12]
    graph.put(
        owner,
        tuple(
            note(owner, name, passage_vector=vector, query_vector=vector, pieces=())
            for name, vector in (("a", NEAR), ("b", NEAR), ("c", FAR))
        ),
    )

    def group(tx: Any) -> None:
        query(
            tx,
            f"CREATE (g:{graph.settings.group_label} {{id:$g, instance:$o, kind:'topic'}}) "
            f"WITH g MATCH (n:{graph.settings.note_label} {{instance:$o}}) "
            "WHERE n.note_id IN ['a', 'b'] CREATE (n)-[:IN_GROUP]->(g)",
            g="topic-" + owner,
            o=owner,
        )

    graph.write(group)
    found = resolve(graph, NEAR, owner, subject_policy())
    assert found.notes == ["a", "b"]
    assert [s.key for s in found.selectors] == [f"group:topic-{owner}", "note:a", "note:b"]
    assert found.holders[0]["hits"] == 2
    assert resolve(graph, (0.0, 1.0, 0.0, 0.0), owner, subject_policy()).selectors == []


def test_a_built_briefing_records_what_it_cites_and_its_parent(briefing: Any) -> None:
    owner, identity, builder, worker = briefing
    reply(worker, success(structured_output=answer()))
    built = builder.build(owner, "retention", (brief_selector("note:" + identity),), "parent-b")
    meta = built["metadata"]
    assert meta["cited"] == [identity]
    assert meta["judged"] == []
    assert meta["pages"] == []
    assert meta["parent"] == "parent-b"


def _ask(tmp_path: Path, owner: str, **changes: Any) -> argparse.Namespace:
    deployment = tmp_path / "recall.json"
    deployment.write_text(
        RecallDeployment(
            instance=owner, cwd=tmp_path, config=tmp_path / "setup.json", state_dir=tmp_path / "s"
        ).model_dump_json(),
        encoding="utf-8",
    )
    values = {
        "instance": owner,
        "subject": "retention",
        "session": "s1",
        "under": "",
        "refocus": False,
        "deployment": deployment,
    }
    return argparse.Namespace(**{**values, **changes})


def serve_ask(
    monkeypatch: pytest.MonkeyPatch,
    graph: Any,
    owner: str,
    vector: tuple[float, ...],
    composed: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """The memory service's side of brief-ask, in process: the subject resolved by meaning
    against ``graph`` for ``owner`` with the packaged subject policy, and each compose request
    recorded and answered with ``composed``."""
    bodies: list[dict[str, Any]] = []

    def resolved(_client: Any, _subject: str) -> Resolved:
        return resolve(graph, vector, owner, subject_policy())

    def compose(_client: Any, _held: Any, body: dict[str, Any], _sent: Any) -> dict[str, Any]:
        bodies.append(body)
        return composed or {"briefing": "b2", "status": "failed"}

    monkeypatch.setattr(brief_ask_cli, "resolved_subject", resolved)
    monkeypatch.setattr(brief_ask_cli, "compose_brief", compose)
    return bodies


class Encoder(CPUEncoder):
    def __init__(self, vector: tuple[float, ...]) -> None:
        self.vector = vector

    def encode(
        self, texts: list[str], passage: bool, *, subjects: list[str] | None = None
    ) -> tuple[tuple[float, ...], ...]:
        return tuple(self.vector for _ in texts)


def test_brief_ask_says_nothing_stored_or_already_covered(
    graph: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = "ask-" + uuid.uuid4().hex[:12]
    graph.put(owner, (note(owner, "a", passage_vector=NEAR, query_vector=NEAR, pieces=()),))
    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    save_session(path, SessionState(messages=6))
    args = _ask(tmp_path, owner)
    serve_ask(monkeypatch, graph, owner, FAR)
    nothing = brief_ask_cli.run_brief_ask(args, None)
    assert nothing["status"] == NOTHING_STORED
    serve_ask(monkeypatch, graph, owner, NEAR)
    monkeypatch.setattr(brief_ask_cli, "stack_of", lambda _args: (None, None))
    monkeypatch.setattr(
        brief_ask_cli, "held_briefings", lambda *_a: [_held(cited=("a",), pages=())]
    )
    covered = brief_ask_cli.run_brief_ask(args, None)
    assert covered["status"] == COVERED
    assert covered["covered_by"] == "b1"
    monkeypatch.setattr(
        brief_ask_cli, "held_briefings", lambda *_a: [_held(cited=("z",), pages=(("a",),))]
    )
    paged = brief_ask_cli.run_brief_ask(args, None)
    assert paged["status"] == ON_PAGE
    assert paged["page"] == 2
    report = brief_ask_cli.run_subject_report(args)
    assert report["requests"] == 3
    assert report["requests_covered"] == 1
    assert report["requests_on_page"] == 1
    assert report["requests_nothing_stored"] == 1


def test_only_explicit_left_outs_count_as_judged() -> None:
    """A skipped, lost or cut note was never judged off the subject."""
    from anamnema.briefing_builder import judged
    from anamnema.briefing_condense import CUT_FOR_SIZE
    from anamnema.briefing_models import (
        LOST_IN_COMBINING,
        UNACCOUNTED,
        BriefDisposition,
        BriefLedger,
    )

    ledger = BriefLedger(("off", "skip", "lost", "cut", "never"))
    ledger.processed = {"off", "skip", "lost", "cut"}
    ledger.left_out = [
        BriefDisposition(note="off", reason="about another project"),
        BriefDisposition(note="skip", reason=UNACCOUNTED),
        BriefDisposition(note="lost", reason=LOST_IN_COMBINING),
        BriefDisposition(note="cut", reason=CUT_FOR_SIZE),
        BriefDisposition(note="never", reason="about another project"),
    ]
    assert judged(ledger, (("a",), ("cut",))) == ["off"]
    held = [_held(cited=("a",), judged=("off",), pages=(("cut",),))]
    assert covered_by(held, ["a", "cut"]) is None
    assert on_page(held, ["a", "cut"]) == (held[0], 2)  # the cut note's page is named
    assert covered_by(held, ["a", "skip"]) is None
    assert on_page(held, ["a", "skip"]) is None


def test_the_subject_question_comes_at_the_first_message_and_every_fifth(
    tmp_path: Path, briefing: Any
) -> None:
    from anamnema.archive_models import digest
    from anamnema.briefing_stack import HeldBrief, StackState
    from anamnema.hook_session import new_window
    from anamnema.subject_reminder import subject_reminder

    owner, identity, builder, worker = briefing
    reply(worker, success(structured_output=answer()))
    built = builder.build(owner, "retention", (brief_selector("note:" + identity),))
    stack = tmp_path / "stack"
    folder = stack / digest([owner, "s1"])
    folder.mkdir(parents=True)
    state = StackState(
        instance=owner,
        session="s1",
        held={"k": HeldBrief(briefing=built["briefing"], page=1, content_bytes=10)},
    )
    written = folder / "stack.json"
    written.write_text(state.model_dump_json(), encoding="utf-8")
    written.chmod(0o600)  # as the stack writes it
    path = tmp_path / "s" / "s1.recall.json"
    path.parent.mkdir()
    roots = (builder.files.root, stack)
    first = subject_reminder(path, "s1", owner, roots)
    assert first is not None
    assert f"{built['briefing']} (retention)" in first
    assert [subject_reminder(path, "s1", owner, roots) for _ in range(4)] == [None] * 4
    assert subject_reminder(path, "s1", owner, roots) is not None  # the sixth message
    new_window(path)
    assert subject_reminder(path, "s1", owner, (None, None)) is not None  # after a compaction
    found = counts(tmp_path / "s" / "s1.subjects.jsonl")
    assert found["exposures"] == 3
    assert found["no_request_exposures"] == 3


def test_a_build_past_the_read_limit_is_ready_with_its_tail() -> None:
    """the first page is still served, the rest is a tail."""
    from anamnema.briefing_models import BriefLedger

    ledger = BriefLedger(("a", "b", "c"))
    ledger.processed, ledger.beyond = {"a"}, {"b", "c"}
    assert ledger.status == "ready"
    ledger.beyond = {"b"}
    assert ledger.status == "partial"  # c was neither read nor past the limit


def test_the_same_subject_asked_again_reads_the_tail() -> None:
    from anamnema.subject_log import continuation

    held = [_held(cited=("n1",), tail=("t1", "t2"), selected=("n1", "t1", "t2"))]
    assert continuation(held, ["n1", "t1"], "retention") == (held[0], ["t1", "t2"])
    assert continuation(held, ["n1", "x9"], "something else") is None  # not its subject
    assert continuation(held, ["n1", "x9"], "retention")[1] == ["t1", "t2"]  # same words
    under = _held(name="b2", parent="b1", selectors=("note:t1",), tail=())
    assert continuation([*held, under], ["n1"], "retention") == (held[0], ["t2"])
    assert continuation([_held(cited=("n1",))], ["n1"], "retention") is None  # no tail


def test_brief_ask_builds_the_tail_under_its_holder(
    graph: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = "tail-" + uuid.uuid4().hex[:12]
    graph.put(owner, (note(owner, "n1", passage_vector=NEAR, query_vector=NEAR, pieces=()),))
    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    save_session(path, SessionState(messages=3))
    holder = _held(cited=("n1",), tail=("t1",), selected=("n1", "t1"), question="retention")
    monkeypatch.setattr(brief_ask_cli, "stack_of", lambda _args: (None, None))
    monkeypatch.setattr(brief_ask_cli, "held_briefings", lambda *_a: [holder])
    bodies = serve_ask(monkeypatch, graph, owner, NEAR)
    answer = brief_ask_cli.run_brief_ask(_ask(tmp_path, owner, subject="retention"), None)
    assert [(b["subject"], b["selectors"], b["parent"]) for b in bodies] == [
        ("retention", ["note:t1"], "b1")
    ]
    assert answer["continues"] == "b1"
    assert counts(tmp_path / "s" / "s1.subjects.jsonl")["requests_continued"] == 1


def test_a_change_under_the_threshold_keeps_the_briefing_behind() -> None:
    """more than 5 notes or 5% changed rebuilds; less says behind."""
    from anamnema.briefing_change import changed_since, rebuild_policy

    policy = rebuild_policy()
    meta = {"started": "2026-11-28T10:00:00+00:00", "selected": [f"n{i}" for i in range(100)]}
    now = [{"id": f"n{i}"} for i in range(100)]
    assert changed_since(meta, now).notes == 0
    later = [{**n, "checked_at": "2026-11-28T11:00:00Z"} if n["id"] == "n1" else n for n in now]
    small = changed_since(meta, [*later, {"id": "new"}])
    assert small.reason == "1 added, 1 checked or rewritten"
    assert not small.due(policy)
    big = changed_since(meta, [*now, *({"id": f"x{i}"} for i in range(6))])
    assert big.due(policy)
    assert changed_since({"selected": []}, now).unknown  # no start recorded: always rebuilt
    bad = changed_since(meta, [{"id": "n1", "rewritten_at": "not a date"}])
    assert bad.unknown
    assert bad.due(policy)


def test_the_behind_line_is_said_once_per_session(tmp_path: Path) -> None:
    from anamnema.briefing_refresh import RefreshDeployment, behind_lines, record_replacements

    deployment = RefreshDeployment(
        instance="aura",
        briefing_root=tmp_path / "b",
        stack_root=tmp_path / "k",
        state_directory=tmp_path / "s",
        continuity_config=tmp_path / "c.json",
    )
    (tmp_path / "s").mkdir()
    record_replacements(tmp_path / "s", "aura", {}, 1 << 20, {"b1": "2 added"})
    first = behind_lines(deployment, "s1", ["b1", "b2"])
    assert first == [
        "Briefing b1 was not rebuilt: 2 added since it was built, under the rebuild threshold. "
        "It does not speak for those notes; search them when they matter."
    ]
    assert behind_lines(deployment, "s1", ["b1"]) == []  # said once
    assert behind_lines(deployment, "s2", ["b1"]) == first  # another session hears it too
    assert behind_lines(deployment, "s3", ["b2"]) == []  # not held there
