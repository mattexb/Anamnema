"""Pasted pictures: odd transcript lines, unsaveable folders and decisions already taken."""

import base64
import json
from pathlib import Path
from typing import Any

import pytest

from anamnema.image_policy import ImagePolicy, image_policy
from anamnema.images_capture import DECIDED, PasteCapture, stop_line
from anamnema.setup_config import SetupError

PNG = b"\x89PNG\r\n\x1a\n" + b"a pasted picture of the rack"
OTHER = b"\x89PNG\r\n\x1a\n" + b"another pasted picture"


def policy_in(tmp_path: Path) -> ImagePolicy:
    return image_policy().model_copy(
        update={"root": tmp_path / "images", "pending_dir": tmp_path / "pending"}
    )


def paste(data: bytes | str, **changes: Any) -> dict[str, Any]:
    encoded = data if isinstance(data, str) else base64.b64encode(data).decode("ascii")
    block = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": encoded},
    }
    record = {
        "type": "user",
        "uuid": "u1",
        "timestamp": "2026-11-28T10:00:00Z",
        "imagePasteIds": [1],
        "message": {"content": [block]},
    }
    return {**record, **changes}


def transcript(tmp_path: Path) -> Path:
    path = tmp_path / "session.jsonl"
    path.write_text(json.dumps({"type": "user", "message": "first"}) + "\n", encoding="utf-8")
    return path


def append(path: Path, *rows: str | dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write((row if isinstance(row, str) else json.dumps(row)) + "\n")


def test_pictures_are_off_until_a_waiting_folder_is_named(tmp_path: Path) -> None:
    no_pending_policy = image_policy().model_copy(update={"pending_dir": None})
    with pytest.raises(SetupError, match="no pending_dir is configured"):
        PasteCapture(no_pending_policy)


def test_lines_that_are_not_pastes_of_pictures_are_skipped(tmp_path: Path) -> None:
    capture = PasteCapture(policy_in(tmp_path))
    path = transcript(tmp_path)
    assert capture.capture("s1", path) == 0
    odd_content = {"message": {"content": ["just text", {"type": "text", "text": "hi"}]}}
    append(
        path,
        "an ordinary line without the marker",
        '{"imagePasteIds": [1], broken',
        '["imagePasteIds"]',
        paste(PNG, type="assistant"),
        paste(PNG, imagePasteIds=[]),
        paste(PNG, **odd_content),
        paste(PNG, message={"content": "a string, not blocks"}),
        paste(PNG, message="not an object"),
        paste(PNG, message={"content": [{"type": "image", "source": "not an object"}]}),
        paste(
            PNG,
            message={"content": [{"type": "image", "source": {"type": "url", "data": "x"}}]},
        ),
        paste("%%% not base64 %%%"),
        paste(b"plain text that is no picture"),
    )
    assert capture.capture("s1", path) == 0
    assert capture.pending() == []


def test_a_new_picture_waits_once_and_a_decided_one_never_comes_back(tmp_path: Path) -> None:
    capture = PasteCapture(policy_in(tmp_path))
    path = transcript(tmp_path)
    capture.capture("s1", path)
    append(path, paste(PNG))
    assert capture.capture("s1", path) == 1
    waiting = capture.pending("s1")
    assert len(waiting) == 1
    assert waiting[0].record == "u1"
    assert waiting[0].session == "s1"
    (capture.root / "s1.offset").write_text("0", encoding="utf-8")
    assert capture.capture("s1", path) == 0
    item, picture = capture.take(waiting[0].sha256)
    assert picture.data == PNG
    assert item.path.is_file()
    capture.decide(item)
    assert (capture.root / DECIDED).read_text(encoding="utf-8").split() == [item.sha256]
    (capture.root / "s1.offset").write_text("0", encoding="utf-8")
    assert capture.capture("s1", path) == 0
    assert capture.pending() == []


def test_a_sidecar_without_its_picture_is_not_waiting(tmp_path: Path) -> None:
    capture = PasteCapture(policy_in(tmp_path))
    path = transcript(tmp_path)
    capture.capture("s1", path)
    append(path, paste(PNG), paste(OTHER, uuid="u2", timestamp="2026-11-28T11:00:00Z"))
    assert capture.capture("s1", path) == 2
    first, second = capture.pending("s1")
    first.path.unlink()
    assert [item.sha256 for item in capture.pending("s1")] == [second.sha256]
    assert capture.take(second.sha256)[0].sha256 == second.sha256
    with pytest.raises(SetupError, match="no pasted picture .* is waiting"):
        capture.take(first.sha256)


def test_a_folder_that_cannot_be_written_is_a_setup_error(tmp_path: Path) -> None:
    capture = PasteCapture(policy_in(tmp_path))
    path = transcript(tmp_path)
    capture.capture("s1", path)
    (capture.root / "s1").write_text("a file where the session folder should be", encoding="utf-8")
    append(path, paste(PNG))
    with pytest.raises(SetupError, match="images: saving"):
        capture.capture("s1", path)


def test_a_transcript_or_offset_that_cannot_be_read_is_a_setup_error(tmp_path: Path) -> None:
    capture = PasteCapture(policy_in(tmp_path))
    with pytest.raises(SetupError, match="images: capture from"):
        capture.capture("s1", tmp_path / "absent.jsonl")
    path = transcript(tmp_path)
    capture.root.mkdir(parents=True)
    (capture.root / "s1.offset").write_text("not a number", encoding="utf-8")
    with pytest.raises(SetupError, match="images: capture from"):
        capture.capture("s1", path)


def test_the_turn_end_line_never_raises_when_capture_fails(tmp_path: Path) -> None:
    policy = policy_in(tmp_path)
    path = transcript(tmp_path)
    capture = PasteCapture(policy)
    capture.root.mkdir(parents=True)
    (capture.root / "s1.offset").write_text("not a number", encoding="utf-8")
    payload = {"session_id": "s1", "transcript_path": str(path)}
    assert stop_line(payload, policy, "aurum") == ""
    assert stop_line(payload, None, "aurum") == ""
