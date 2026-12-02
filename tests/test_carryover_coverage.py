"""Carry-over built from its deployment files, an encoder that fails, and a reaching vector."""

import json
from pathlib import Path
from typing import Any

import pytest
from test_carryover import HEARING, RETENTION
from test_carryover import carry as carry
from test_continuity import continuity as continuity

from anamnema.briefing_files import BriefFiles, brief_file_policy
from anamnema.briefing_render import RenderedBrief
from anamnema.carryover import Carry, carry_context, carry_policy
from anamnema.hook_session import (
    SessionState,
    load_session,
    new_window,
    record_session,
    save_session,
)
from anamnema.setup_config import SetupError


def test_a_policy_file_that_cannot_be_read_or_validated_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match=r"invalid carry-over policy \(FileNotFoundError\)"):
        carry_policy(tmp_path / "absent.json")
    invalid = tmp_path / "policy.json"
    invalid.write_text("{}", encoding="utf-8")
    with pytest.raises(SetupError, match=r"invalid carry-over policy \(ValidationError\)"):
        carry_policy(invalid)
    data = json.loads(carry_policy().model_dump_json())
    invalid.write_text(json.dumps({**data, "carry_words": 7}), encoding="utf-8")
    assert carry_policy(invalid).carry_words == 7


def test_a_carry_is_built_from_its_roots_and_refuses_another_assistant(
    continuity: Any, tmp_path: Path
) -> None:
    config_file = tmp_path / "continuity.json"
    config_file.write_text(continuity.config.model_dump_json(), encoding="utf-8")
    roots = (tmp_path / "bundles", tmp_path / "stack", config_file)
    with pytest.raises(SetupError, match="differs from the continuity deployment"):
        Carry(roots, "someone-else", "session-one", lambda texts: [])
    built = Carry(roots, "example", "session-one", lambda texts: [RETENTION for _ in texts])
    assert built.path is None
    assert built.held() == []
    files = BriefFiles(roots[0], brief_file_policy())
    meta = {"status": "ready", "subject": "retention", "cited": ["n-retention"]}
    identity = files.save(
        "example", RenderedBrief(("Retention is fourteen days.\n",), (1,), (), "Review.\n"), meta
    )
    told = built.deliver([], "unused")
    assert told == []
    assert "Retention is fourteen days." in built.body(identity)


def test_an_encoder_that_fails_brings_every_briefing_back_loaded(carry: Any) -> None:
    found, path = carry

    def down(texts: list[str]) -> list[list[float]]:
        raise SetupError("the encoder does not answer")

    found.embed = down
    save_session(path, SessionState(last_vector=tuple(RETENTION)))
    new_window(path)
    told = carry_context(path, found, "go on", set())
    assert told.count("came back after the compaction") == 2
    assert load_session(path).unread == ()


def test_a_message_close_to_an_unread_briefing_reaches_it(carry: Any) -> None:
    found, path = carry
    save_session(path, SessionState(last_vector=tuple(RETENTION)))
    new_window(path)
    carry_context(path, found, "go on", set())
    assert len(load_session(path).unread) == 1
    record_session(path, (), 0, last_vector=tuple(HEARING))
    reached = carry_context(path, found, "go on", set())
    assert "reaches briefing" in reached
    assert load_session(path).unread == ()


def test_a_delivery_without_a_state_file_records_no_row(carry: Any) -> None:
    found, path = carry
    held = found.held()
    found.path = None
    told = found.deliver(held[:1], "Briefing {name} ({question}) is back.")
    assert len(told) == 2
    assert told[0].startswith("Briefing ")
    assert not path.exists()
