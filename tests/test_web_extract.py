"""A saved web result becomes checked, stable facts; failures retry and then get stuck."""

import json
import os
import time
from pathlib import Path

import pytest

from anamnema.native_judge import Judgement
from anamnema.setup_config import SetupError
from anamnema.speech_policy import speech_policy
from anamnema.web_capture import WebCall, WebCapture, web_capture_policy
from anamnema.web_extract import (
    WebExtractor,
    WebFact,
    WebFacts,
    WebFolders,
    fact_id,
    source_line,
    web_extract_policy,
)

CAPTURE = web_capture_policy()
EXTRACT, PROMPT = web_extract_policy()
SPEECH = speech_policy()
SHAPED_WORD = "Xq7#Lm2vRt9!"


class FakeJudge:
    """Answers every prompt with the same facts, or fails, and keeps the prompts it saw."""

    def __init__(self, facts=(), error=None):
        self.facts = tuple(facts)
        self.error = error
        self.prompts = []

    def judge(self, prompt, schema):
        self.prompts.append(prompt)
        if self.error:
            raise SetupError(self.error)
        return Judgement(schema(facts=self.facts), ("model",), "id")


def fact(text="Water boils at 100 C at sea level.", basis="search answer"):
    return WebFact(text=text, source="search answer", basis=basis, date="not stated")


def setup(tmp_path, judge, tool="WebSearch", code=0):
    folders = WebFolders(tmp_path / "pending", tmp_path / "facts")
    given = (
        {"query": "kettle"}
        if tool == "WebSearch"
        else {"url": "https://example.org", "prompt": "q"}
    )
    call = WebCall("s1", tool, "toolu_1", given, "Water boils at 100 C.", code=code)
    WebCapture(folders.pending, CAPTURE, SPEECH).save(call)
    extractor = WebExtractor(folders, (CAPTURE, EXTRACT, PROMPT), judge, SPEECH)
    return extractor, folders, call.capture_id()


def facts_of(folders, capture):
    return json.loads((folders.facts / "s1" / f"{capture}.json").read_text(encoding="utf-8"))


def test_a_search_becomes_facts_with_stable_ids_and_the_capture_is_done(tmp_path):
    judge = FakeJudge([fact()])
    extractor, folders, capture = setup(tmp_path, judge)
    (outcome,) = extractor.run(5)
    assert (outcome.facts, outcome.error) == (1, "")
    written = facts_of(folders, capture)
    (one,) = written["facts"]
    assert one["id"] == fact_id(capture, 0, one["text"])
    assert written["tool"] == "WebSearch"
    assert (folders.pending / "s1" / EXTRACT.done_folder / f"{capture}.json").is_file()
    assert extractor.waiting() == []


def test_the_prompt_holds_the_source_and_the_result(tmp_path):
    judge = FakeJudge([fact()])
    extractor, _, _ = setup(tmp_path, judge)
    extractor.run(1)
    (prompt,) = judge.prompts
    assert "=== RESULT OF THE SEARCH: kettle ===" in prompt
    assert "Water boils at 100 C." in prompt


def test_a_fetch_keeps_its_address_and_question(tmp_path):
    extractor, folders, capture = setup(tmp_path, FakeJudge([fact(basis="quoted")]), "WebFetch")
    extractor.run(1)
    written = facts_of(folders, capture)
    assert written["fetch"] == "https://example.org"
    assert written["fetch_prompt"] == "q"


def test_a_failed_fetch_gets_no_model_call_and_no_facts(tmp_path):
    judge = FakeJudge([fact(basis="quoted")])
    extractor, folders, capture = setup(tmp_path, judge, "WebFetch", code=EXTRACT.failed_code)
    (outcome,) = extractor.run(1)
    assert outcome.facts == 0
    assert judge.prompts == []
    assert facts_of(folders, capture)["facts"] == []


def test_a_basis_the_tool_cannot_have_fails_the_run(tmp_path):
    extractor, _, _ = setup(tmp_path, FakeJudge([fact(basis="quoted")]))
    (outcome,) = extractor.run(1)
    assert "basis" in outcome.error
    assert len(extractor.waiting()) == 1


def test_more_facts_than_the_limit_fail_the_run(tmp_path):
    many = [fact(f"fact {n}") for n in range(EXTRACT.max_facts + 1)]
    extractor, _, _ = setup(tmp_path, FakeJudge(many))
    (outcome,) = extractor.run(1)
    assert "limit" in outcome.error


def test_a_password_shape_in_a_fact_is_masked(tmp_path):
    extractor, folders, capture = setup(tmp_path, FakeJudge([fact(f"the key {SHAPED_WORD}")]))
    extractor.run(1)
    assert SHAPED_WORD not in json.dumps(facts_of(folders, capture))


def test_failures_retry_then_the_capture_is_stuck(tmp_path):
    extractor, folders, capture = setup(tmp_path, FakeJudge(error="model unavailable"))
    for _ in range(EXTRACT.max_attempts):
        (outcome,) = extractor.run(1)
        assert outcome.error == "model unavailable"
    stuck = folders.pending / "s1" / EXTRACT.stuck_folder
    assert (stuck / f"{capture}.json").is_file()
    tries = json.loads((stuck / f"{capture}.attempts").read_text(encoding="utf-8"))
    assert len(tries) == EXTRACT.max_attempts
    assert extractor.waiting() == []


def test_a_stale_claim_is_taken_back(tmp_path):
    extractor, folders, capture = setup(tmp_path, FakeJudge([fact()]))
    waiting = folders.pending / "s1" / f"{capture}.json"
    claimed = folders.pending / "s1" / EXTRACT.claimed_folder / f"{capture}.json"
    claimed.parent.mkdir()
    waiting.replace(claimed)
    old = time.time() - EXTRACT.claim_seconds - 1
    os.utime(claimed, (old, old))
    assert extractor.waiting() == [waiting]


def test_a_capture_another_worker_took_is_skipped(tmp_path, monkeypatch):
    extractor, _, _ = setup(tmp_path, FakeJudge([fact()]))
    monkeypatch.setattr(Path, "replace", lambda *_: (_ for _ in ()).throw(FileNotFoundError()))
    assert extractor.run(1) == []


def test_unwritable_facts_folder_fails_the_run(tmp_path):
    extractor, folders, _ = setup(tmp_path, FakeJudge([fact()]))
    folders.facts.write_text("not a folder", encoding="utf-8")
    (outcome,) = extractor.run(1)
    assert "cannot be written" in outcome.error


def test_source_line_names_a_search_or_a_fetch():
    assert source_line({"tool": "WebSearch", "input": {"query": "q"}}) == "SEARCH: q"
    fetch = {"tool": "WebFetch", "input": {"url": "u", "prompt": "p"}}
    assert source_line(fetch) == "FETCH OF u FOR: p"


def test_policy_from_a_file_reads_its_own_prompt(tmp_path):
    (tmp_path / "web.json").write_text(
        json.dumps({"extract": {**EXTRACT.model_dump(mode="json"), "prompt_file": "p.txt"}}),
        encoding="utf-8",
    )
    (tmp_path / "p.txt").write_text("{source} {text}", encoding="utf-8")
    _, prompt = web_extract_policy(tmp_path / "web.json")
    assert prompt == "{source} {text}"


def test_unreadable_policy_is_an_error(tmp_path):
    with pytest.raises(SetupError):
        web_extract_policy(tmp_path / "missing.json")


def test_schema_refuses_an_empty_fact():
    with pytest.raises(ValueError, match="text"):
        WebFacts.model_validate_json(
            '{"facts":[{"text":"","source":"s","basis":"quoted","date":"d"}]}'
        )
