"""The note-to-concept linker (the source project Linker port): labels, states and guarded proposals."""

import json
from typing import Any, cast

import pytest

from anamnema.concept_linker import FAILED, LINKED, NO_FIT, ConceptLinker, concept_link_policy
from anamnema.concepts import load_vocabulary
from anamnema.setup_config import SetupError
from anamnema.speech_policy import speech_policy


class Model:
    """The local model stand-in: answers a fixed JSON text and keeps the prompts it was sent."""

    identity = {"alias": "fixture-model"}

    def __init__(self, answer: object) -> None:
        self.answer, self.prompts = answer, list[str]()

    def generate(self, body: dict[str, Any]) -> str:
        self.prompts.append(str(body["messages"][0]["content"]))
        return self.answer if isinstance(self.answer, str) else json.dumps(self.answer)


def _linker(answer: object) -> tuple[ConceptLinker, Model]:
    model = Model(answer)
    return ConceptLinker(cast(Any, model), concept_link_policy(), speech_policy()), model


NOTES = [
    {"id": "real-a", "text": "Run the full gate before calling code work done.", "kind": "rule"},
    {"id": "real-b", "text": "The office printer is on the second floor.", "kind": "decision"},
    {"id": "real-c", "text": "Never commit with a failing test.", "kind": "failure"},
    {"id": "real-d", "text": "Pin package versions on install.", "kind": "principle"},
]


def test_every_judged_note_gets_its_state_and_a_left_out_one_keeps_its_links() -> None:
    answer = {
        "links": {"n1": ["code-quality-gate"], "n2": [], "n3": ["no-such-concept"]},
        "proposed": {},
    }
    linker, model = _linker(answer)
    links = linker.link(NOTES, {"real-a": ["owner: run the gate first"]}, load_vocabulary(), {})
    states = {s["note"]: (s["state"], s["reason"]) for s in links.states}
    assert states["real-a"] == (LINKED, "code-quality-gate")
    assert states["real-b"] == (NO_FIT, "judged: no concept applies")
    assert states["real-c"] == (NO_FIT, "only unknown concepts: no-such-concept")
    assert states["real-d"] == (FAILED, "not in the answer")
    assert links.bindings == {"real-a": ["code-quality-gate"], "real-b": [], "real-c": []}
    assert "real-d" not in links.bindings
    assert links.model == "fixture-model"
    prompt = model.prompts[0]
    assert "real-a" not in prompt
    assert '"label":"n1"' in prompt
    assert "owner: run the gate first" in prompt
    assert "code-quality-gate" in prompt


def test_a_guarded_proposal_is_kept_and_a_failed_one_leaves_no_link() -> None:
    good = {
        "definition": "Rotating a log file by hand.",
        "aliases": ["logrotate"],
        "fires_on": {"tool": "Bash", "command": "logrotate -f /etc/logrotate.conf"},
        "not_on": {"tool": "Bash", "command": "tail -f /var/log/syslog"},
    }
    bad = {**good, "aliases": ["log"], "definition": "Too broad."}
    answer = {
        "links": {"n1": ["log-rotation"], "n2": ["log-broad"], "n3": [], "n4": []},
        "proposed": {"log-rotation": good, "log-broad": bad},
    }
    linker, _ = _linker(answer)
    links = linker.link(NOTES, {}, load_vocabulary(), {"log-old": ""})
    assert [p.concept.id for p in links.proposals] == ["log-rotation"]
    assert [r["id"] for r in links.rejected] == ["log-broad"]
    assert links.bindings["real-a"] == ["log-rotation"]
    assert links.bindings["real-b"] == []


def test_an_answer_outside_the_schema_writes_nothing() -> None:
    linker, _ = _linker("not json at all")
    vocabulary = load_vocabulary()
    with pytest.raises(SetupError, match="invalid structured answer"):
        linker.link(NOTES[:1], {}, vocabulary, {})
    vocabulary = load_vocabulary()
    with pytest.raises(SetupError, match="batch"):
        linker.link([], {}, vocabulary, {})


def test_only_a_shown_decision_or_rule_moved_to_another_known_kind_is_kept() -> None:
    answer = {
        "links": {"n1": [], "n2": [], "n3": [], "n4": []},
        "proposed": {},
        "kinds": {
            "n1": {"kind": "rule", "why": "unchanged"},
            "n2": {"kind": "outcome", "why": "a result"},
            "n3": {"kind": "design", "why": "a failure is not checked"},
            "n4": {"kind": "opinion", "why": "not a kind"},
            "n9": {"kind": "fact", "why": "not shown"},
        },
    }
    linker, model = _linker(answer)
    links = linker.link(NOTES, {}, load_vocabulary(), {})
    assert links.kinds == [
        {"id": "real-b", "was": "decision", "kind": "outcome", "reason": "a result"}
    ]
    assert concept_link_policy().kind_check_instructions in model.prompts[0]
