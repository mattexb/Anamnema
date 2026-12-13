"""A live read takes the complete lines present at open; a strict read refuses any change."""

import hashlib
import os
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import JsonValue

from anamnema.archive_models import Kind
from anamnema.ingest_config import archive_settings
from anamnema.setup_config import SetupError
from anamnema.substrates.claude import ClaudeAdapter

LINE = '{"type": "user", "timestamp": "2026-01-01", "message": "hello"}\n'
LATER = LINE.replace("hello", "later")


def reader(change: Callable[[], None]) -> ClaudeAdapter:
    """An adapter whose first classification lets the host change the file mid-read."""
    done: list[bool] = []

    class Changing(ClaudeAdapter):
        def classify(self, source: dict[str, JsonValue]) -> Kind | None:
            if not done:
                done.append(True)
                change()
            return super().classify(source)

    return Changing(archive_settings())


def messages(path: Path, adapter: ClaudeAdapter, *, live: bool) -> list[JsonValue]:
    read = adapter.read(path, "owner", "s1", live=live)
    return [record.source["message"] for record in read.records]


def test_live_lines_appended_while_read_belong_to_a_later_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text(LINE, encoding="utf-8")

    def append() -> None:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(LATER)

    read = reader(append).read(path, "owner", "s1", live=True)
    assert [record.source["message"] for record in read.records] == ["hello"]
    assert read.sha256 == hashlib.sha256(LINE.encode("utf-8")).hexdigest()


def test_live_paused_partial_tail_does_not_hide_the_complete_lines(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text(LINE + '{"type": "user", "timest', encoding="utf-8")
    assert messages(path, ClaudeAdapter(archive_settings()), live=True) == ["hello"]


def test_strict_append_while_read_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text(LINE, encoding="utf-8")

    def append() -> None:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(LATER)

    with pytest.raises(SetupError, match="changed while being read"):
        messages(path, reader(append), live=False)


@pytest.mark.parametrize("live", [True, False])
def test_same_length_rewrite_while_read_is_refused(tmp_path: Path, live: bool) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text(LINE, encoding="utf-8")
    os.utime(path, ns=(0, 0))  # the rewrite must not land in the same timestamp tick

    def rewrite() -> None:
        with path.open("r+", encoding="utf-8") as stream:
            stream.write(LINE.replace("hello", "HELLO"))

    with pytest.raises(SetupError, match="changed while being read"):
        messages(path, reader(rewrite), live=live)


@pytest.mark.parametrize("live", [True, False])
def test_replaced_or_truncated_transcript_is_refused(tmp_path: Path, live: bool) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text(LINE, encoding="utf-8")

    def replace() -> None:
        other = tmp_path / "other.jsonl"
        other.write_text(LINE, encoding="utf-8")
        other.replace(path)

    def truncate() -> None:
        with path.open("r+b") as stream:
            stream.truncate(0)

    for change in (replace, truncate):
        path.write_text(LINE, encoding="utf-8")
        with pytest.raises(SetupError, match="changed while being read"):
            messages(path, reader(change), live=live)


def test_strict_keeps_valid_final_json_without_a_newline(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text(LINE + LATER.rstrip("\n"), encoding="utf-8")
    assert messages(path, ClaudeAdapter(archive_settings()), live=False) == ["hello", "later"]


@pytest.mark.parametrize("live", [True, False])
def test_malformed_complete_line_still_fails(tmp_path: Path, live: bool) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text(LINE + '{"type": "user", "timest\n' + LATER, encoding="utf-8")
    with pytest.raises(SetupError, match="invalid transcript record at physical line 2"):
        messages(path, ClaudeAdapter(archive_settings()), live=live)
