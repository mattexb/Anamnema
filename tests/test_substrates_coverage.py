"""Claude hook payloads missing a session or source, and a transcript that cannot be read."""

import os
from pathlib import Path
from typing import Any

import pytest
from pydantic import JsonValue

from anamnema.archive_models import Kind
from anamnema.continuity_config import continuity_policy
from anamnema.ingest_config import archive_settings
from anamnema.setup_config import SetupError
from anamnema.substrates.claude import ClaudeAdapter
from anamnema.substrates.claude_hooks import continuity_event

POLICY = continuity_policy()
FIELDS, EVENTS = POLICY.native_fields, POLICY.native_events


def start_payload(**changes: Any) -> dict[str, Any]:
    base = {FIELDS["event"]: EVENTS["start"], FIELDS["session"]: "s1", FIELDS["source"]: "compact"}
    return {**base, **changes}


def test_a_hook_without_a_session_id_is_refused() -> None:
    for session in (None, "", 7):
        sessionless_payload = start_payload(**{FIELDS["session"]: session})
        with pytest.raises(SetupError, match="requires a session id"):
            continuity_event(sessionless_payload, "start", POLICY)


def test_a_session_start_without_a_source_is_refused() -> None:
    for source in (None, "", 3):
        sourceless_payload = start_payload(**{FIELDS["source"]: source})
        with pytest.raises(SetupError, match="requires a source"):
            continuity_event(sourceless_payload, "start", POLICY)


def test_a_valid_start_carries_the_session_and_source() -> None:
    event = continuity_event(start_payload(), "start", POLICY)
    assert (event.session, event.source) == ("s1", "compact")


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_a_transcript_that_cannot_be_read_is_a_setup_error(tmp_path: Path) -> None:
    adapter = ClaudeAdapter(archive_settings())
    transcript = tmp_path / "t.jsonl"
    transcript.write_text("{}\n", encoding="utf-8")
    transcript.chmod(0)
    with pytest.raises(SetupError, match="cannot be read"):
        adapter.read(transcript, "owner", "s1")


def test_a_transcript_that_grows_past_the_limit_while_read_is_refused(tmp_path: Path) -> None:
    transcript = tmp_path / "t.jsonl"
    line = '{"type": "user", "timestamp": "2026-01-01", "message": "hello"}\n'
    transcript.write_text(line, encoding="utf-8")
    limit = len(line.encode("utf-8")) + 2

    class Growing(ClaudeAdapter):
        def classify(self, source: dict[str, JsonValue]) -> Kind | None:
            with transcript.open("a", encoding="utf-8") as stream:
                stream.write("x" * 10 + "\n")
            return super().classify(source)

    settings = archive_settings().model_copy(update={"max_file_bytes": limit})
    growing = Growing(settings)
    with pytest.raises(SetupError, match="grew beyond configured read limit"):
        growing.read(transcript, "owner", "s1")
