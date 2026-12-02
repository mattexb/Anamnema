"""Held briefings carried over a compaction (the source project carryover port, alignment feature 12)."""

from pathlib import Path
from typing import Any

import pytest
from test_continuity import continuity as continuity

from anamnema.briefing_files import BriefFiles, brief_file_policy
from anamnema.briefing_policy import briefing_policy
from anamnema.briefing_render import RenderedBrief
from anamnema.briefing_stack import BriefStack, stack_policy
from anamnema.carryover import Carry, carry_context, carry_policy, named_in, reached, split_held
from anamnema.hook_session import SessionState, load_session, new_window, save_session
from anamnema.subject_log import Held

RETENTION = [1.0, 0.0, 0.0, 0.0]
HEARING = [0.0, 1.0, 0.0, 0.0]


def _held(name: str, question: str) -> Held:
    return Held(name, question, "ready", ("n-" + name,), (), (), (), (), "")


def test_only_the_last_subject_comes_back_loaded() -> None:
    held = [_held("a", "retention"), _held("b", "hearing")]
    assert split_held(held, RETENTION, [RETENTION, HEARING], 0.82) == (["b"], {"b": HEARING})
    assert split_held(held, (), [RETENTION, HEARING], 0.82) == ([], {})  # no subject: all
    assert split_held(held[:1], RETENTION, [RETENTION], 0.82) == ([], {})  # one: loaded
    assert reached({"b": HEARING}, HEARING, 0.82) == ["b"]
    bodies = {"a": "retention days policy", "b": "microphone array speaker retention"}
    assert named_in("the microphone array again", bodies, ["b"], 2) == ["b"]
    assert named_in("retention policy", bodies, ["b"], 2) == []  # retention is in both


@pytest.fixture
def carry(continuity: Any, tmp_path: Path) -> tuple[Carry, Path]:
    files = BriefFiles(tmp_path / "bundles", brief_file_policy())
    stack = BriefStack(tmp_path / "stack", files, continuity, briefing_policy(), stack_policy())
    owner = continuity.config.instance
    for subject, text in (
        ("retention", "Retention is fourteen days.\n"),
        ("hearing", "The microphone array sits on the robot head.\n"),
    ):
        meta = {"status": "ready", "subject": subject, "cited": ["n-" + subject]}
        identity = files.save(owner, RenderedBrief((text,), (1,), (), "Review.\n"), meta)
        stack.deliver("session-one", identity)
    found = object.__new__(Carry)
    found.files, found.stack_root, found.instance = files, tmp_path / "stack", owner
    found.session, found.stack, found.policy = "session-one", stack, carry_policy()
    by_subject = {"retention": RETENTION, "hearing": HEARING}
    found.embed = lambda texts: [by_subject[t] for t in texts]
    path = tmp_path / "s" / "session-one.recall.json"
    path.parent.mkdir()
    return found, path


def test_after_a_compaction_the_other_briefing_waits_until_reached(carry: Any) -> None:
    found, path = carry
    save_session(path, SessionState(last_vector=tuple(RETENTION)))
    new_window(path)
    state = load_session(path)
    assert state.carry_pending
    assert state.carry_vector == tuple(RETENTION)
    first = carry_context(path, found, "go on", set())
    assert "(retention) came back after the compaction" in first
    assert "is held, not loaded: hearing" in first
    held = {e.question: e.name for e in found.held()}
    assert load_session(path).unread == (held["hearing"],)
    assert carry_context(path, found, "go on", set()) == ""  # nothing reached
    reached_now = carry_context(path, found, "check the microphone array", set())
    assert f"reaches briefing {held['hearing']} (hearing)" in reached_now
    assert load_session(path).unread == ()


def test_a_note_coming_back_reaches_its_briefing(carry: Any) -> None:
    found, path = carry
    save_session(path, SessionState(last_vector=tuple(RETENTION)))
    new_window(path)
    carry_context(path, found, "go on", set())
    assert "reaches briefing" in carry_context(path, found, "something", {"n-hearing"})


def test_without_a_subject_every_briefing_comes_back(carry: Any) -> None:
    found, path = carry
    new_window(path)
    told = carry_context(path, found, "go on", set())
    assert told.count("came back after the compaction") == 2
    assert carry_context(path, None, "go on", set()) == ""
