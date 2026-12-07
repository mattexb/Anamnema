"""Web capture: an unwritable store, oversized hook input, unreadable policy and bad lines."""

import io
import json
from argparse import Namespace
from pathlib import Path

import pytest
from test_web_capture import POLICY, SPEECH, search_payload, transcript_lines, write_transcript

from anamnema.setup_config import SetupError
from anamnema.web_capture import (
    WebCall,
    WebCapture,
    calls_in,
    capture_payload,
    run_web_capture,
    web_capture_policy,
)


@pytest.fixture
def blocked(tmp_path: Path) -> WebCapture:
    """A store whose folder cannot be made: a regular file sits where its parent should be."""
    (tmp_path / "occupied").write_text("a file, not a folder", encoding="utf-8")
    return WebCapture(tmp_path / "occupied" / "web", POLICY, SPEECH)


def test_an_unreadable_capture_policy_is_a_setup_error(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match="invalid web capture policy"):
        web_capture_policy(tmp_path / "absent.json")
    broken = tmp_path / "web.json"
    broken.write_text(json.dumps({"other": {}}), encoding="utf-8")
    with pytest.raises(SetupError, match=r"invalid web capture policy \(KeyError\)"):
        web_capture_policy(broken)


def test_a_capture_that_cannot_be_written_is_a_setup_error(blocked: WebCapture) -> None:
    call = WebCall("s1", "WebSearch", "toolu_1", {"query": "tea"}, "Tea is a drink.", "", "")
    with pytest.raises(SetupError, match="cannot be written"):
        blocked.save(call)


def test_nothing_failed_before_the_store_exists(tmp_path: Path) -> None:
    assert WebCapture(tmp_path / "absent", POLICY, SPEECH).failed() == []


def test_a_save_and_its_marker_both_failing_is_reported_as_such(blocked: WebCapture) -> None:
    assert capture_payload(search_payload(), blocked, POLICY) == "save and marker failed"


def test_the_hook_tells_the_session_when_a_search_could_not_be_saved(tmp_path: Path) -> None:
    (tmp_path / "occupied").write_text("a file, not a folder", encoding="utf-8")
    args = Namespace(web_dir=tmp_path / "occupied" / "web", web_policy=None)
    answer = run_web_capture(args, io.StringIO(json.dumps(search_payload())))
    assert f"run: anamnema web-rescue --web-dir {args.web_dir} --session" in answer["systemMessage"]
    assert "save and marker failed" in answer["systemMessage"]


def test_hook_input_over_the_configured_bound_is_refused(tmp_path: Path) -> None:
    section = POLICY.model_copy(update={"max_input_bytes": 20}).model_dump(mode="json")
    policy_file = tmp_path / "web.json"
    policy_file.write_text(json.dumps({"capture": section}), encoding="utf-8")
    args = Namespace(web_dir=tmp_path / "web", web_policy=policy_file)
    answer = run_web_capture(args, io.StringIO(json.dumps(search_payload())))
    assert "exceeds configured bound" in answer["systemMessage"]
    assert not (tmp_path / "web").exists()


def test_a_transcript_line_that_is_not_json_is_skipped_and_the_rest_is_read(
    tmp_path: Path,
) -> None:
    transcript = tmp_path / "s1.jsonl"
    write_transcript(transcript, ['WebSearch {not json "name"', *transcript_lines()])
    calls = list(calls_in(transcript, "s1", POLICY))
    assert [call.tool_use_id for call in calls] == ["toolu_5"]


def test_transcript_lines_that_are_not_tool_calls_are_passed_over(tmp_path: Path) -> None:
    transcript = tmp_path / "s1.jsonl"
    text_block = {"message": {"content": [{"type": "text", "text": "Web results follow"}]}}
    stray = {
        "message": {
            "content": [{"type": "tool_result", "tool_use_id": "never-asked", "content": "x"}]
        }
    }
    write_transcript(
        transcript,
        [
            json.dumps({"type": "user"}),
            json.dumps(text_block),
            json.dumps(stray),
            *transcript_lines(),
        ],
    )
    assert [call.tool_use_id for call in calls_in(transcript, "s1", POLICY)] == ["toolu_5"]
