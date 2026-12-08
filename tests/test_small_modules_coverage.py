"""Small public guards: policies, hook commands, lesson support, speech, entry point."""

import argparse
import runpy
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from anamnema import notes_request
from anamnema.archive_models import Record
from anamnema.extraction_config import ExtractionConfig, extraction_config
from anamnema.hook_merge import HookBinding, merge_hooks
from anamnema.judge_config import JudgeConfig
from anamnema.lesson_models import LessonEpisode, LessonRoute, validate_support
from anamnema.merge_policy import MergePolicy, merge_policy
from anamnema.search_log import SearchTrace, search_record
from anamnema.setup_config import SetupError
from anamnema.source_policy import source_policy
from anamnema.speech_policy import speech_policy
from anamnema.substrates.claude_speech import ClaudeSpeechReader
from anamnema.usefulness import judge, record_use, usefulness_policy
from anamnema.web_chain import run_web_run

NOTHING: Any = None


def test_a_hook_command_argument_is_one_plain_line() -> None:
    for argument in ("two\nlines", "carriage\rreturn", "nul\x00byte"):
        with pytest.raises(ValidationError, match="must fit single lines"):
            HookBinding(event="Stop", command=("/bin/anamnema", argument), timeout_seconds=5)
    binding = HookBinding(event="Stop", command=("/bin/anamnema", "stop-hook"), timeout_seconds=5)
    assert binding.group()["hooks"][0]["command"] == "/bin/anamnema stop-hook"


def test_merge_model_options_cannot_replace_the_request(tmp_path: Path) -> None:
    values = merge_policy().model_dump(mode="json")
    for key in ("model", "messages", "response_format", "max_tokens", "stream"):
        with pytest.raises(ValidationError, match="reserved request keys"):
            MergePolicy.model_validate({**values, "model_options": {key: 1}})
    with pytest.raises(SetupError, match="merge configuration cannot be read or validated"):
        merge_policy(tmp_path / "absent.json")


def test_extraction_collections_and_credentials_are_checked_together() -> None:
    values = extraction_config().model_dump(mode="json")
    with pytest.raises(ValidationError, match="invalid result collection identifier"):
        ExtractionConfig.model_validate({**values, "chunks_collection": "bad name; drop"})
    with pytest.raises(ValidationError, match="selected together"):
        ExtractionConfig.model_validate({**values, "model_keyring_entry": "models/notes"})
    with pytest.raises(ValidationError, match="selected together"):
        ExtractionConfig.model_validate({**values, "model_keyring_field": "token"})


def test_a_source_policy_that_is_missing_or_wrong_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match=r"invalid source policy \(FileNotFoundError\)"):
        source_policy(tmp_path / "absent.json")
    wrong = tmp_path / "wrong.json"
    wrong.write_text("{}", encoding="utf-8")
    with pytest.raises(SetupError, match=r"invalid source policy \(ValidationError\)"):
        source_policy(wrong)


def test_the_prompt_the_package_ships_must_be_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    notes_request.load_template.cache_clear()
    monkeypatch.setattr(notes_request, "files", lambda _package: tmp_path)
    try:
        with pytest.raises(SetupError, match="packaged notes prompt cannot be read"):
            notes_request.load_template()
    finally:
        monkeypatch.undo()
        notes_request.load_template.cache_clear()
    assert "{slice}" in notes_request.load_template()


def _episode(note: str, records: tuple[str, ...] = ("r1",)) -> LessonEpisode:
    return LessonEpisode(
        note=note, evidence="observed", event=f"event-{note}", event_reason="", records=records
    )


def test_a_lesson_needs_distinct_evidence_notes_with_source_records() -> None:
    route = LessonRoute(condition="c", correction="k", notes=("n1",), exception=False)
    validate_support((_episode("n1"),), (route,))
    with pytest.raises(ValueError, match="distinct evidence notes"):
        validate_support((), (route,))
    first_episode = _episode("n1")
    second_episode = _episode("n1")
    with pytest.raises(ValueError, match="distinct evidence notes"):
        validate_support((first_episode, second_episode), (route,))
    recordless_episode = _episode("n1", records=())
    with pytest.raises(ValueError, match="need source records"):
        validate_support((recordless_episode,), (route,))


def test_the_use_judgement_is_off_without_floors_and_ignores_empty_turns() -> None:
    policy = usefulness_policy()
    off = policy.model_copy(update={"use_floor": None})
    assert judge({"a": 0.9}, off) == ([], [])
    quiet = {"used": [], "unused": [], "judged": 0}
    assert record_use(NOTHING, NOTHING, "aurum", ("An answer.", ["a"], True), off) == quiet
    assert record_use(NOTHING, NOTHING, "aurum", ("   ", ["a"], True), policy) == quiet
    assert record_use(NOTHING, NOTHING, "aurum", ("An answer.", [], True), policy) == quiet


def test_a_usefulness_policy_that_is_missing_or_wrong_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match=r"invalid usefulness policy \(FileNotFoundError\)"):
        usefulness_policy(tmp_path / "absent.json")
    wrong = tmp_path / "wrong.json"
    wrong.write_text("{}", encoding="utf-8")
    with pytest.raises(SetupError, match=r"invalid usefulness policy \(ValidationError\)"):
        usefulness_policy(wrong)


def _record(role: str, text: str) -> Record:
    source = {"type": role, "message": {"content": text}}
    return Record("a", "claude", "s", "conversation", "2026-01-01", 1, source)


def test_text_that_is_only_a_host_wrapper_is_no_dialogue_and_a_wrapped_harness_is_dropped() -> None:
    reader = ClaudeSpeechReader(speech_policy())
    assert reader.translate(_record("assistant", "<system-reminder>x</system-reminder>"), 1) == (
        "no_dialogue_text"
    )
    wrapped = "<user_query>\n# AGENTS.md instructions\nnot a human\n</user_query>"
    assert reader.translate(_record("user", wrapped), 1) == "harness"
    kept = reader.translate(_record("user", "<user_query>\nplease keep it\n</user_query>"), 1)
    assert not isinstance(kept, str)
    assert kept.text == "please keep it"


def test_running_the_package_as_a_program_prints_the_usage_and_exits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["anamnema", "--help"])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_module("anamnema", run_name="__main__")
    assert stopped.value.code == 0
    assert "usage: " in capsys.readouterr().out


def test_web_run_goes_through_the_chain_and_finds_nothing_waiting(tmp_path: Path) -> None:
    executable = tmp_path / "anamnema"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    judge_file = tmp_path / "judge.json"
    judge_file.write_text(
        JudgeConfig(executable=executable, cwd=tmp_path, model="fixture-model").model_dump_json(),
        encoding="utf-8",
    )
    args = argparse.Namespace(
        web_dir=tmp_path / "web",
        facts_dir=tmp_path / "facts",
        judge_config=judge_file,
        instance="aurum",
        chain_executable=executable,
        store_arg=[],
    )
    result = run_web_run(args)
    assert result["stopped"] == "nothing waiting"
    assert result["failed"] == 0
    assert result["rounds"] == 1
    assert result["files"] == 0


def test_a_search_record_keeps_the_rerank_order_only_when_the_cut_was_made() -> None:
    trace = SearchTrace("aurum", "retention", 0.8, [["n1", 0.9]], ["n1"], [["n1", 0.7]])
    page = {"page": 1, "above_floor": 1, "notes": [{"id": "n1"}]}
    cut = search_record(trace, 50, {**page, "rerank": {"status": "reranked", "kept": 1}})
    assert cut["rerank"]["order"] == [["n1", 0.7]]
    assert cut["delivered"] == ["n1"]
    off = search_record(trace, 50, {**page, "rerank": {"status": "disabled"}})
    assert off["rerank"] == {"status": "disabled"}


def test_settings_with_no_hooks_and_nothing_to_install_stay_untouched() -> None:
    merged = merge_hooks({"permissions": {"allow": ["Read"]}}, (), ())
    assert merged.settings == {"permissions": {"allow": ["Read"]}}
    assert not merged.changed
    assert "hooks" not in merged.settings
