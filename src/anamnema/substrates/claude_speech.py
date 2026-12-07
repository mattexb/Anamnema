"""Claude-only native message translation, adapted from the reviewed reader."""

import re
from typing import Literal

from anamnema.archive_models import Record
from anamnema.memhub_parsing import (
    is_harness_injection,
    is_host_generated_user_turn,
    strip_host_wrappers,
    text_content,
)
from anamnema.speech import Row
from anamnema.speech_policy import ClaudeSpeech
from anamnema.substrates.speech_base import SpeechReader


def _owner_refusal(text: str, schema: ClaudeSpeech) -> str | None:
    """Why a user-typed turn is not the owner's speech, or none when it is."""
    if text.startswith(schema.injected_prefixes):
        return "injected"
    if is_harness_injection(text, schema.harness_scan_characters) or is_host_generated_user_turn(
        text
    ):
        return "harness"
    return None


def _peer_body(text: str, schema: ClaudeSpeech) -> str:
    """The words of another session's message, tagged or not."""
    if schema.peer_body_pattern:
        found = re.search(schema.peer_body_pattern, text, re.DOTALL)
        if found:
            return found.group("body").strip()
    if not schema.peer_body_end:
        return ""
    rest = text[len(schema.peer_prefix) :]
    end = rest.rfind(schema.peer_body_end)
    return (rest if end < 0 else rest[:end]).strip()


def _peer_row(text: str, schema: ClaudeSpeech, number: int, record: Record) -> Row | str:
    """Another session's message, read under the name its signature gives.

    A sender in ``own_names`` is the assistant itself; any other signed sender is a named
    member; an unsigned message stays unread, as before (Matteo 2026-12-06).
    """
    body = _peer_body(text, schema)
    found = (
        re.search(schema.peer_from_pattern, body, re.MULTILINE)
        if body and schema.peer_from_pattern
        else None
    )
    if found is None:
        return "peer"
    name = found.group("name").strip()
    if name in schema.own_names:
        return Row(number, "agent", body, record)
    return Row(number, "member", body, record, name)


class ClaudeSpeechReader(SpeechReader):
    """Tool/peer/relay/injected rows never become owner speech for the model."""

    def translate(self, record: Record, number: int) -> Row | str:
        """Extract only native dialogue text; archive still retains every original block."""
        schema = self.policy.claude
        source = record.source
        if source.get(schema.sidechain_key):
            return "sidechain"
        message = source.get(schema.message_key)
        content = message.get(schema.content_key) if isinstance(message, dict) else message
        text = text_content(content, frozenset({schema.text_block_type}))
        if text is None:
            return "no_dialogue_text"
        if source.get(schema.meta_key):
            if not text.startswith(schema.peer_prefix):
                return "injected_meta"
            return _peer_row(text, schema, number, record)
        if text.strip() in schema.tool_placeholders:
            return "tool_placeholder"
        text = re.sub(schema.artifact_marker_pattern, "", text)
        native_type = source.get(schema.type_key)
        speaker: Literal["owner", "agent"]
        if native_type == schema.assistant_type:
            speaker = "agent"
        elif native_type in schema.user_types:
            refusal = _owner_refusal(text, schema)
            if refusal is not None:
                return refusal
            speaker = "owner"
        else:
            return "unsupported_native_role"
        stripped = strip_host_wrappers(text)
        if not stripped:
            return "no_dialogue_text"
        if speaker == "owner" and is_harness_injection(stripped, schema.harness_scan_characters):
            return "harness"
        return Row(number, speaker, stripped, record)
