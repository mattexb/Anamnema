"""Each split fact checked against the whole answer: kept, its condition put back, or dropped."""

import json
from pathlib import Path
from typing import Literal

import pytest

from anamnema.native_judge import Judgement
from anamnema.setup_config import SetupError, StrictModel
from anamnema.speech_policy import speech_policy
from anamnema.web_capture import WebCall, WebCapture, web_capture_policy
from anamnema.web_extract import WebExtractor, WebFact, WebFacts, WebFolders, web_extract_policy
from anamnema.web_review import WebCheck, WebChecks, facts_block, reviewed, web_review_prompt

CAPTURE = web_capture_policy()
EXTRACT, PROMPT = web_extract_policy()
SPEECH = speech_policy()
RESULT = "A patch lets the importer read CSV files that have a header row {x}."
GENERAL = {"text": "The importer reads CSV files.", "source": "a patch", "basis": "search answer"}
EMPTY = {**GENERAL, "text": "A blog has an example of the importer."}
KEPT = {**GENERAL, "text": "The importer issue is open."}
type Verdict = Literal["keep", "condition", "drop"]
SCOPED = "A patch lets the importer read CSV files that have a header row."


class ScriptedJudge:
    """Answers the split with facts and the review with checks; keeps every prompt."""

    def __init__(self, facts: tuple[WebFact, ...], checks: tuple[WebCheck, ...]) -> None:
        self.facts, self.checks = facts, checks
        self.prompts: list[str] = []

    def judge[AnswerT: StrictModel](self, prompt: str, schema: type[AnswerT]) -> Judgement[AnswerT]:
        self.prompts.append(prompt)
        answer = WebFacts(facts=self.facts) if schema is WebFacts else WebChecks(checks=self.checks)
        return Judgement(schema.model_validate(answer.model_dump()), ("model",), "id")


def check(fact: str, verdict: Verdict, text: str = "") -> WebCheck:
    return WebCheck(fact=fact, verdict=verdict, text=text)


def web_fact(text: str) -> WebFact:
    return WebFact(text=text, source="a patch", basis="search answer", date="not stated")


def test_the_packaged_review_prompt_is_read_and_holds_its_three_places() -> None:
    prompt = web_review_prompt(EXTRACT)
    assert prompt is not None
    assert all(mark in prompt for mark in ("{source}", "{text}", "{facts}"))


def test_a_policy_without_a_review_prompt_has_none(tmp_path: Path) -> None:
    assert web_review_prompt(EXTRACT.model_copy(update={"review_prompt_file": None})) is None


@pytest.mark.parametrize(("body", "reason"), [(None, "invalid"), ("{source}{text}", "facts")])
def test_a_review_prompt_missing_or_without_its_places_is_refused(
    tmp_path: Path, body: str | None, reason: str
) -> None:
    if body is not None:
        (tmp_path / "web_review_prompt.txt").write_text(body, encoding="utf-8")
    with pytest.raises(SetupError, match=reason):
        web_review_prompt(EXTRACT, tmp_path / "web.json")


def test_a_fact_that_lost_its_case_gets_it_back_and_an_empty_one_goes() -> None:
    judge = ScriptedJudge(
        (), (check("f1", "condition", SCOPED), check("f2", "drop"), check("f3", "keep"))
    )
    facts = reviewed([GENERAL, EMPTY, KEPT], "Check {facts}", judge, SPEECH)
    assert facts == [{**GENERAL, "text": SCOPED}, KEPT]
    assert judge.prompts == [f"Check {facts_block([GENERAL, EMPTY, KEPT])}"]


def test_no_facts_ask_the_judge_nothing() -> None:
    judge = ScriptedJudge((), ())
    assert not reviewed([], "{facts}", judge, SPEECH)
    assert not judge.prompts


@pytest.mark.parametrize(
    ("checks", "reason"),
    [
        ((check("f1", "keep"),), "without a verdict"),
        ((check("f1", "keep"), check("f1", "keep")), "names fact"),
        ((check("f9", "keep"), check("f2", "keep")), "names fact"),
        ((check("f1", "condition", " "), check("f2", "keep")), "with no text"),
    ],
)
def test_a_review_that_does_not_judge_every_fact_once_is_refused(
    checks: tuple[WebCheck, ...], reason: str
) -> None:
    judge = ScriptedJudge((), checks)
    with pytest.raises(SetupError, match=reason):
        reviewed([GENERAL, KEPT], "{facts}", judge, SPEECH)


def test_the_extractor_reviews_the_split_facts_with_the_whole_answer(tmp_path: Path) -> None:
    folders = WebFolders(tmp_path / "pending", tmp_path / "facts")
    call = WebCall("s1", "WebSearch", "toolu_1", {"query": "importer csv"}, RESULT)
    WebCapture(folders.pending, CAPTURE, SPEECH).save(call)
    judge = ScriptedJudge(
        (web_fact(GENERAL["text"]), web_fact(EMPTY["text"])),
        (check("f1", "condition", SCOPED), check("f2", "drop")),
    )
    extractor = WebExtractor(
        folders, (CAPTURE, EXTRACT, PROMPT), judge, SPEECH, review_prompt="{source}|{text}|{facts}"
    )
    (outcome,) = extractor.run(5)
    assert (outcome.facts, outcome.error) == (1, "")
    stored = json.loads((folders.facts / "s1" / f"{call.capture_id()}.json").read_text("utf-8"))
    assert [f["text"] for f in stored["facts"]] == [SCOPED]
    split = facts_block([{"text": GENERAL["text"]}, {"text": EMPTY["text"]}])
    assert judge.prompts[1] == f"SEARCH: importer csv|{RESULT}|{split}"
