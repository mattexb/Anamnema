"""A web search is saved whole, masked, owner-only and once per call, and rescued later."""

import io
import json
import stat
from argparse import Namespace
from pathlib import Path

import pytest

from anamnema.setup_config import SetupError
from anamnema.speech import scrub_prose
from anamnema.speech_policy import speech_policy
from anamnema.web_capture import (
    WebCapture,
    calls_in,
    capture_payload,
    result_text,
    run_web_capture,
    run_web_rescue,
    web_capture_binding,
    web_capture_policy,
)

POLICY = web_capture_policy()
SPEECH = speech_policy()
OWNER_ONLY = 0o600
# A synthetic password shape: mixed case, digits and a symbol, nothing real.
SHAPED_WORD = "Xq7#Lm2vRt9!"


def search_payload(session="s1", use="toolu_1", query="kettle boiling point"):
    return {
        "session_id": session,
        "tool_name": "WebSearch",
        "tool_use_id": use,
        "tool_input": {"query": query},
        "tool_response": {
            "query": query,
            "results": [
                {
                    "tool_use_id": "srv",
                    "content": [{"title": "Kettles", "url": "https://example.org/k"}],
                },
                "Water boils at 100 C at sea level.",
            ],
        },
    }


def fetch_payload(code=200):
    return {
        "session_id": "s1",
        "tool_name": "WebFetch",
        "tool_use_id": "toolu_2",
        "tool_input": {"url": "https://example.org/page", "prompt": "what does it say"},
        "tool_response": {"code": code, "result": "The page says hello."},
    }


@pytest.fixture
def capture(tmp_path):
    return WebCapture(tmp_path / "web", POLICY, SPEECH)


def saved(capture):
    return [json.loads(path.read_text(encoding="utf-8")) for path in capture.waiting()]


def test_search_is_saved_as_the_transcript_writes_it(capture):
    assert capture_payload(search_payload(), capture, POLICY) == "saved"
    (record,) = saved(capture)
    assert record["tool"] == "WebSearch"
    assert record["input"] == {"query": "kettle boiling point"}
    assert record["result"].startswith('Web search results for query: "kettle boiling point"')
    assert "https://example.org/k" in record["result"]
    assert "Water boils at 100 C" in record["result"]


def test_capture_file_is_owner_only(capture):
    capture_payload(search_payload(), capture, POLICY)
    (path,) = capture.waiting()
    assert stat.S_IMODE(path.stat().st_mode) == OWNER_ONLY
    assert not list(path.parent.glob("*.part"))


def test_same_call_twice_is_one_capture_and_a_repeat_search_is_another(capture):
    assert capture_payload(search_payload(), capture, POLICY) == "saved"
    assert capture_payload(search_payload(), capture, POLICY) == "saved before"
    assert capture_payload(search_payload(use="toolu_9"), capture, POLICY) == "saved"
    assert len(capture.waiting()) == 2


def test_fetch_keeps_its_http_code_and_prompt(capture):
    capture_payload(fetch_payload(code=404), capture, POLICY)
    (record,) = saved(capture)
    assert record["code"] == 404
    assert record["input"]["prompt"] == "what does it say"
    assert record["result"] == "The page says hello."


def test_other_tools_and_sessionless_calls_are_not_saved(capture):
    other = {**search_payload(), "tool_name": "Bash"}
    assert capture_payload(other, capture, POLICY) == "not a web tool"
    assert capture_payload({**search_payload(), "session_id": ""}, capture, POLICY) == "no session"
    assert capture.waiting() == []


def test_password_shape_is_masked_in_query_and_result(capture):
    payload = search_payload(query=f"login {SHAPED_WORD}")
    payload["tool_response"]["results"].append(f"use {SHAPED_WORD} to sign in")
    capture_payload(payload, capture, POLICY)
    (record,) = saved(capture)
    assert SHAPED_WORD not in json.dumps(record)
    assert "[secret]" in record["input"]["query"]


def test_long_result_is_cut_and_marked(tmp_path):
    small = POLICY.model_copy(update={"max_result_bytes": 10})
    capture = WebCapture(tmp_path / "web", small, SPEECH)
    payload = search_payload()
    capture_payload(payload, capture, small)
    (record,) = saved(capture)
    assert record["cut"] is True
    assert len(record["result"].encode("utf-8")) <= small.max_result_bytes


def test_failed_save_leaves_a_marker(tmp_path, monkeypatch):
    capture = WebCapture(tmp_path / "web", POLICY, SPEECH)
    real = WebCapture._write

    def refuse_capture(self, target, text):
        if POLICY.failed_folder not in target.parts:
            raise SetupError("disk full")
        real(self, target, text)

    monkeypatch.setattr(WebCapture, "_write", refuse_capture)
    assert capture_payload(search_payload(), capture, POLICY) == "save failed, marked"
    (marker,) = capture.failed()
    assert marker["tool_use_id"] == "toolu_1"
    assert "query" not in json.dumps(marker)


def transcript_lines(use="toolu_5", is_error=False):
    ask = {
        "timestamp": "2026-11-29T10:00:00Z",
        "message": {
            "content": [
                {"type": "tool_use", "id": use, "name": "WebSearch", "input": {"query": "tea"}}
            ]
        },
    }
    answer = {
        "message": {
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": use,
                    "is_error": is_error,
                    "content": [{"type": "text", "text": "Tea is a drink."}],
                }
            ]
        }
    }
    return [json.dumps(ask), json.dumps(answer)]


def write_transcript(path: Path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_rescue_reads_the_session_and_its_subagents_and_skips_errors(tmp_path, capture):
    transcript = tmp_path / "project" / "s1.jsonl"
    write_transcript(transcript, transcript_lines())
    agent = tmp_path / "project" / "s1" / POLICY.subagent_folder / "agent-a.jsonl"
    write_transcript(agent, [*transcript_lines("toolu_6"), *transcript_lines("toolu_7", True)])
    assert capture.rescue("s1", transcript) == 2
    records = saved(capture)
    assert sorted(r["agent"] for r in records) == ["", "agent-a"]
    assert all(r["result"] == "Tea is a drink." for r in records)
    assert capture.rescue("s1", transcript) == 0


def test_rescue_clears_the_marker_of_a_call_it_saved(tmp_path, capture):
    transcript = tmp_path / "s1.jsonl"
    write_transcript(transcript, transcript_lines())
    (call,) = calls_in(transcript, "s1", POLICY)
    capture.mark_failed(call, "SetupError")
    capture.rescue("s1", transcript)
    assert capture.failed() == []


def test_the_rescue_command_lists_failed_saves_and_saves_a_session_again(tmp_path):
    web = tmp_path / "web"
    transcript = tmp_path / "s1.jsonl"
    write_transcript(transcript, transcript_lines())
    capture = WebCapture(web, POLICY, speech_policy())
    (call,) = calls_in(transcript, "s1", POLICY)
    capture.mark_failed(call, "SetupError")
    listed = run_web_rescue(Namespace(web_dir=web, web_policy=None, session=None, transcript=None))
    assert len(listed["failed"]) == 1
    args = Namespace(web_dir=web, web_policy=None, session="s1", transcript=transcript)
    assert run_web_rescue(args) == {"session": "s1", "saved": 1}
    assert capture.failed() == []
    with pytest.raises(SetupError, match="both --session and --transcript"):
        run_web_rescue(Namespace(web_dir=web, web_policy=None, session="s1", transcript=None))


def test_unreadable_transcript_is_an_error(tmp_path):
    with pytest.raises(SetupError):
        list(calls_in(tmp_path / "missing.jsonl", "s1", POLICY))


def test_result_text_handles_every_shape():
    assert result_text(None) == ""
    assert result_text(["a", "b"]) == "a\nb"
    assert result_text({"text": "t"}) == "t"
    assert result_text({"other": 1}) == '{"other": 1}'


def test_hook_saves_and_answers_nothing(tmp_path):
    args = Namespace(web_dir=tmp_path / "web", web_policy=None)
    assert run_web_capture(args, io.StringIO(json.dumps(search_payload()))) == {}
    assert len(list((tmp_path / "web").glob("*/*.json"))) == 1


def test_hook_with_bad_input_gives_a_visible_notice(tmp_path):
    args = Namespace(web_dir=tmp_path / "web", web_policy=None)
    answer = run_web_capture(args, io.StringIO("{not json"))
    assert "systemMessage" in answer


def test_binding_is_post_tool_on_the_web_tools_only(tmp_path):
    binding = web_capture_binding(Path("/usr/bin/anamnema"), tmp_path, POLICY)
    assert binding.event == "PostToolUse"
    assert binding.matcher == "WebSearch|WebFetch"
    assert binding.command[-1] == str(tmp_path / POLICY.pending_folder)


def test_binding_refuses_relative_paths(tmp_path):
    with pytest.raises(SetupError):
        web_capture_binding(Path("anamnema"), tmp_path, POLICY)


@pytest.mark.parametrize(
    "text",
    [
        "**Phi-4-mini-Instruct-2026** scored well",
        "see https://example.org/a/Xq7Lm2vRt9AbCdEfGhIjKlMn",
        "Thermal%20TandemVu%202026%20Report",
        "_Qwen3-Coder-30B-A3B_",
    ],
)
def test_prose_keeps_names_addresses_and_encoded_titles(text):
    assert scrub_prose(text, SPEECH) == (text, 0)


def test_prose_still_masks_a_password_shape():
    text, masked = scrub_prose(f"the key is **{SHAPED_WORD}** here", SPEECH)
    assert SHAPED_WORD not in text
    assert "**[secret]**" in text
    assert masked == 1
