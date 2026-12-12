"""A concept list too large for one prompt is judged in pages, and each note gets one outcome
from every page's answer: existing concepts first, a proposal only when every page agrees, never
a no_fit or a new concept on a missing or conflicting answer."""

import json
from typing import Any, cast

import pytest
from test_concept_link_cli_coverage import PROPOSAL

from anamnema.concept_linker import FAILED, LINKED, NO_FIT, ConceptLinker, concept_link_policy
from anamnema.concepts import load_vocabulary
from anamnema.native_judge import JudgePromptError
from anamnema.setup_config import SetupError
from anamnema.speech_policy import speech_policy

NOTES = [
    {"id": "real-a", "text": "Run the full gate before calling code work done.", "kind": "rule"},
    {"id": "real-b", "text": "The office printer is on the second floor.", "kind": "decision"},
    {"id": "real-c", "text": "Rotate the service log by hand when it fills.", "kind": "failure"},
    {"id": "real-d", "text": "Pin package versions on install.", "kind": "decision"},
]


class Pages:
    """A model that answers each call with the next answer and keeps every prompt."""

    identity = {"alias": "fixture-model"}

    def __init__(self, *answers: object, limit: int | None = None) -> None:
        self.answers, self.prompts = list(answers), list[str]()
        if limit is not None:
            self.max_input_bytes = limit

    def generate(self, body: dict[str, Any]) -> str:
        self.prompts.append(str(body["messages"][0]["content"]))
        answer = self.answers[len(self.prompts) - 1]
        return answer if isinstance(answer, str) else json.dumps(answer)


def paged(model: Pages, pages: int = 2) -> ConceptLinker:
    """A linker whose budget cuts the packaged list into about ``pages`` pages for NOTES."""
    whole = ConceptLinker(cast(Any, model), concept_link_policy(), speech_policy())
    vocabulary = load_vocabulary()
    full = len(whole.prompt(NOTES, {}, vocabulary).encode())
    bare = len(whole.prompt(NOTES, {}, vocabulary.__class__(vocabulary.version, {})).encode())
    budget = bare + (full - bare) // pages + 200
    policy = concept_link_policy().model_copy(update={"max_prompt_bytes": budget})
    return ConceptLinker(cast(Any, model), policy, speech_policy())


def answer(links: dict[str, list[str]], **extra: object) -> dict[str, object]:
    return {"links": links, "proposed": {}, **extra}


def test_a_list_that_fits_is_one_call_as_before() -> None:
    model = Pages(answer({"n1": ["code-quality-gate"], "n2": [], "n3": [], "n4": []}))
    linker = ConceptLinker(cast(Any, model), concept_link_policy(), speech_policy())
    assert len(linker.pages(NOTES, {}, load_vocabulary())) == 1
    links = linker.link(NOTES, {}, load_vocabulary(), {})
    assert len(model.prompts) == 1
    assert links.bindings["real-a"] == ["code-quality-gate"]


def test_mixed_notes_get_one_outcome_each_from_every_page() -> None:
    first = answer({"n1": ["code-quality-gate"], "n2": [], "n3": [], "n4": []})
    second = answer(
        {"n1": [], "n2": [], "n3": ["log-rotation"]},
        proposed={"log-rotation": PROPOSAL},
    )
    model = Pages(first, second)
    linker = paged(model)
    pages = linker.pages(NOTES, {}, load_vocabulary())
    assert len(pages) == 2
    assert sorted(c for p in pages for c in p.concepts) == sorted(load_vocabulary().concepts)
    links = linker.link(NOTES, {}, load_vocabulary(), {})
    states = {s["note"]: s["state"] for s in links.states}
    assert states == {"real-a": LINKED, "real-b": NO_FIT, "real-c": LINKED, "real-d": FAILED}
    assert links.bindings == {
        "real-a": ["code-quality-gate"],
        "real-b": [],
        "real-c": ["log-rotation"],
    }
    assert [p.concept.id for p in links.proposals] == ["log-rotation"]
    assert len(model.prompts) == 2
    for prompt in model.prompts:
        assert len(prompt.encode()) <= linker.policy.max_prompt_bytes


def test_an_existing_concept_on_any_page_wins_over_a_proposal_elsewhere() -> None:
    first = answer({"n1": ["code-quality-gate"], "n2": [], "n3": [], "n4": []})
    second = answer(
        {"n1": ["log-rotation"], "n2": [], "n3": [], "n4": []},
        proposed={"log-rotation": PROPOSAL},
    )
    links = paged(Pages(first, second)).link(NOTES, {}, load_vocabulary(), {})
    assert links.bindings["real-a"] == ["code-quality-gate"]
    assert links.proposals == []


@pytest.mark.parametrize(
    "second",
    [
        answer(
            {"n1": [], "n2": [], "n3": ["log-rotation"], "n4": []},
            proposed={"log-rotation": {**PROPOSAL, "definition": "Something else entirely."}},
        ),
        answer(
            {"n1": [], "n2": [], "n3": ["log-trimming"], "n4": []},
            proposed={"log-trimming": {**PROPOSAL, "aliases": ["logtrim"]}},
        ),
    ],
)
def test_conflicting_proposals_across_pages_fail_the_note_never_create_a_concept(
    second: dict[str, object],
) -> None:
    first = answer(
        {"n1": [], "n2": [], "n3": ["log-rotation"], "n4": []},
        proposed={"log-rotation": PROPOSAL},
    )
    links = paged(Pages(first, second)).link(NOTES, {}, load_vocabulary(), {})
    states = {s["note"]: s["state"] for s in links.states}
    assert states["real-c"] == FAILED
    assert "real-c" not in links.bindings
    assert links.proposals == []


def test_a_proposal_the_review_closed_is_refused_and_its_note_fails() -> None:
    first = answer(
        {"n1": [], "n2": [], "n3": ["log-rotation"], "n4": []}, proposed={"log-rotation": PROPOSAL}
    )
    second = answer({"n1": [], "n2": [], "n3": [], "n4": []})
    links = paged(Pages(first, second)).link(NOTES, {}, load_vocabulary(), {"log-rotation": ""})
    assert {s["note"]: s["state"] for s in links.states}["real-c"] == FAILED
    assert links.proposals == []


def test_a_page_that_cannot_be_judged_fails_the_whole_batch() -> None:
    first = answer({"n1": ["code-quality-gate"], "n2": [], "n3": [], "n4": []})
    model = Pages(first, "not json")
    with pytest.raises(SetupError):
        paged(model).link(NOTES, {}, load_vocabulary(), {})
    assert len(model.prompts) == 2


def test_kind_corrections_count_only_when_the_pages_agree() -> None:
    agree = {"n2": {"kind": "fact", "why": "rows"}}
    first = answer(
        {"n1": [], "n2": [], "n3": [], "n4": []}, kinds={**agree, "n4": {"kind": "fact"}}
    )
    second = answer(
        {"n1": [], "n2": [], "n3": [], "n4": []}, kinds={**agree, "n4": {"kind": "outcome"}}
    )
    links = paged(Pages(first, second)).link(NOTES, {}, load_vocabulary(), {})
    assert [(k["id"], k["kind"]) for k in links.kinds] == [("real-b", "fact")]


def test_notes_alone_or_one_concept_alone_over_the_budget_judge_nothing() -> None:
    model = Pages()
    vocabulary = load_vocabulary()
    whole = ConceptLinker(cast(Any, model), concept_link_policy(), speech_policy())
    bare = len(whole.prompt(NOTES, {}, vocabulary.__class__(vocabulary.version, {})).encode())
    tight = concept_link_policy().model_copy(update={"max_prompt_bytes": bare - 1})
    with pytest.raises(JudgePromptError, match="before any concept"):
        ConceptLinker(cast(Any, model), tight, speech_policy()).link(NOTES, {}, vocabulary, {})
    one = concept_link_policy().model_copy(update={"max_prompt_bytes": bare + 5})
    with pytest.raises(JudgePromptError, match="one concept alone"):
        ConceptLinker(cast(Any, model), one, speech_policy()).link(NOTES, {}, vocabulary, {})
    assert model.prompts == []


def test_a_budget_over_the_judges_own_limit_is_refused() -> None:
    with pytest.raises(SetupError, match="over the judge's input limit"):
        ConceptLinker(cast(Any, Pages(limit=1000)), concept_link_policy(), speech_policy())
