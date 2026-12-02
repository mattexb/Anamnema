"""The stop gate on transcripts with odd lines, odd owner messages and a damaged cache."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from anamnema.stop_gate import read_gate, utc_now

GO_WORDS = ("go", "go on", "do it")
NOW = datetime(2026, 11, 2, 6, 0, tzinfo=UTC)


def line(entry: dict[str, Any]) -> str:
    return json.dumps(entry)


def user(content: Any, at: str = "2026-11-02T05:30:00Z", **extra: Any) -> dict[str, Any]:
    return {"type": "user", "timestamp": at, "message": {"content": content}, **extra}


def transcript(tmp_path: Path, *rows: str) -> Path:
    path = tmp_path / "session.jsonl"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def gate(path: Path, cache: Path | None = None) -> Any:
    return read_gate(path, GO_WORDS, 4, 12.0, NOW, cache)


def test_a_launch_is_read_from_tool_results_of_either_shape(tmp_path: Path) -> None:
    path = transcript(
        tmp_path,
        line(
            user(
                [
                    {"type": "text", "text": "a note beside the result"},
                    {"type": "tool_result", "content": "Command running in background with ID: b1"},
                ]
            )
        ),
        line(
            user(
                [
                    {
                        "type": "tool_result",
                        "content": [{"type": "text", "text": "Monitor started (task m1"}, 7],
                    }
                ]
            )
        ),
    )
    found = gate(path)
    assert found.waiting_on == ["b1", "m1"]
    assert found.open is False


def test_a_line_that_names_a_launch_but_is_not_json_is_skipped(tmp_path: Path) -> None:
    path = transcript(
        tmp_path,
        "Command running in background with ID: broken {",
        line(
            user([{"type": "tool_result", "content": "Command running in background with ID: ok1"}])
        ),
    )
    assert gate(path).waiting_on == ["ok1"]


def test_only_the_owners_own_typed_message_makes_a_go_turn(tmp_path: Path) -> None:
    for owner in (
        user("go on"),
        user([{"type": "text", "text": "go"}, {"type": "image"}]),
    ):
        assert gate(transcript(tmp_path, line(owner))).go_turn is True
    for ignored in (
        user("go on", isMeta=True),
        user(None),
        user([{"type": "image"}]),
        user("<system-reminder>go on</system-reminder>"),
        user("/clear go on"),
        {"type": "assistant", "message": {"content": "go on"}},
    ):
        assert gate(transcript(tmp_path, line(ignored))).go_turn is False


def test_a_user_line_that_is_not_json_never_decides_the_turn(tmp_path: Path) -> None:
    path = transcript(tmp_path, line(user("go on")), '{"type": "user", broken')
    assert gate(path).go_turn is True


def test_a_cache_of_another_transcript_or_beyond_the_file_is_ignored(tmp_path: Path) -> None:
    path = transcript(
        tmp_path,
        line(
            user([{"type": "tool_result", "content": "Command running in background with ID: c1"}])
        ),
    )
    cache = tmp_path / "cache" / "gate.json"
    assert gate(path, cache).waiting_on == ["c1"]
    stored = json.loads(cache.read_text(encoding="utf-8"))
    cache.write_text(json.dumps({**stored, "transcript": "/another.jsonl"}), encoding="utf-8")
    assert gate(path, cache).waiting_on == ["c1"]
    cache.write_text(json.dumps({**stored, "offset": 10**9}), encoding="utf-8")
    assert gate(path, cache).waiting_on == ["c1"]


def test_a_damaged_cache_is_a_fresh_start(tmp_path: Path) -> None:
    path = transcript(
        tmp_path,
        line(
            user([{"type": "tool_result", "content": "Command running in background with ID: d1"}])
        ),
    )
    cache = tmp_path / "gate.json"
    for damaged in ("not json", json.dumps({"offset": "x"}), json.dumps([1, 2]), "{}"):
        cache.write_text(damaged, encoding="utf-8")
        assert gate(path, cache).waiting_on == ["d1"]


def test_a_cache_that_cannot_be_written_only_costs_a_re_read(tmp_path: Path) -> None:
    path = transcript(
        tmp_path,
        line(
            user([{"type": "tool_result", "content": "Command running in background with ID: e1"}])
        ),
    )
    blocker = tmp_path / "blocker"
    blocker.write_text("a file where the cache folder should be", encoding="utf-8")
    assert gate(path, blocker / "gate.json").waiting_on == ["e1"]


def test_an_unreadable_transcript_opens_the_gate(tmp_path: Path) -> None:
    assert gate(tmp_path / "absent.jsonl").open is True


def test_the_clock_is_utc_and_current() -> None:
    assert abs(utc_now() - datetime.now(UTC)) < timedelta(seconds=5)
