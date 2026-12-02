"""Capture policy guards, record-level marks and the owner prompt that opens each turn."""

from pathlib import Path

import pytest

from anamnema.archive_models import Record, Snapshot
from anamnema.marked_capture import capture_policy, owner_turns, record_marks
from anamnema.setup_config import SetupError
from anamnema.speech_policy import speech_policy


def _record(
    kind: str, source: dict[str, object], *, session: str = "session-one", line: int = 1
) -> Record:
    return Record("fixture", "claude", session, kind, "2026-01-01T10:00:00Z", line, source)


def _agent(text: str, uuid: str, line: int = 2) -> Record:
    source = {
        "type": "assistant",
        "sessionId": "session-one",
        "uuid": uuid,
        "message": {"content": [{"type": "text", "text": text}]},
    }
    return _record("conversation", source, line=line)


def _owner(text: str, uuid: str, line: int = 1) -> Record:
    source = {
        "type": "user",
        "sessionId": "session-one",
        "uuid": uuid,
        "message": {"content": [{"type": "text", "text": text}]},
    }
    return _record("conversation", source, line=line)


def test_a_grammar_without_the_named_groups_is_refused() -> None:
    speech = speech_policy().model_copy(update={"marked_pattern": r"(?P<marker>fact): (.*)"})
    target = capture_policy()
    with pytest.raises(SetupError, match="marker, text and entity groups"):
        target.check(speech)


def test_a_role_naming_an_unconfigured_kind_is_refused() -> None:
    policy = capture_policy().model_copy(update={"failure_kinds": ("nonexistent",)})
    speech_rules = speech_policy()
    with pytest.raises(SetupError, match="unconfigured kind"):
        policy.check(speech_rules)


def test_one_kind_cannot_be_failure_and_principle() -> None:
    policy = capture_policy().model_copy(update={"principle_kinds": ("failure",)})
    speech_rules = speech_policy()
    with pytest.raises(SetupError, match="must be distinct"):
        policy.check(speech_rules)


def test_a_policy_file_that_is_missing_or_broken_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match=r"invalid capture policy \(FileNotFoundError\)"):
        capture_policy(tmp_path / "absent.json")
    broken = tmp_path / "broken.json"
    broken.write_text('{"schema_version": 2}', encoding="utf-8")
    with pytest.raises(SetupError, match=r"invalid capture policy \(ValidationError\)"):
        capture_policy(broken)


def test_a_record_whose_native_session_differs_from_its_envelope_is_refused() -> None:
    source = {"type": "assistant", "sessionId": "another-session", "message": {"content": []}}
    mismatched_record = _record("conversation", source)
    capture_rules = capture_policy()
    speech_rules = speech_policy()
    with pytest.raises(SetupError, match="native session differs"):
        record_marks(mismatched_record, capture_rules, speech_rules)


def test_only_a_conversation_record_carries_marks() -> None:
    summary = _record("summary", {"type": "summary", "sessionId": "session-one"})
    assert record_marks(summary, capture_policy(), speech_policy()) == ()


def test_each_agent_record_knows_the_owner_prompt_that_opened_its_turn() -> None:
    policy, speech = capture_policy(), speech_policy()
    before = _agent("A reply before anyone asked.", "agent-0", line=1)
    first = _owner("Check the rack.", "owner-1", line=2)
    reply = _agent("fact: The rack is full.", "agent-1", line=3)
    tool_result = _record(
        "conversation",
        {
            "type": "user",
            "sessionId": "session-one",
            "uuid": "tool-1",
            "message": {"content": [{"type": "tool_result", "content": "ok"}]},
        },
        line=4,
    )
    second = _owner("Now the cables.", "owner-2", line=5)
    after = _agent("Counted.", "agent-2", line=6)
    summary = _record("summary", {"type": "summary", "sessionId": "session-one"}, line=7)
    snapshot = Snapshot(
        Path("synthetic.jsonl"),
        "synthetic",
        (before, first, reply, tool_result, second, after, summary),
        0,
        0,
        False,
    )
    turns = owner_turns(snapshot, policy, speech)
    opened_first = (first.identity, "Check the rack.")
    assert turns == {
        reply.identity: opened_first,
        tool_result.identity: opened_first,
        after.identity: (second.identity, "Now the cables."),
    }
