"""The note-to-concept linker: which activities each advice note matters before.

Ported from the source project (7b8d1c9): ``Linker``, ``Links`` and ``_proposals`` of ``concepts.py`` and
the linker settings. A batch of advice notes (``link_kinds``) goes to the model under short
labels (n1, n2, ...; real ids are mapped back in code), each note whole, with code's candidates
(the concepts whose aliases its words name) and its cited source rows. Every judged note gets a
link state: ``linked`` to the known concepts named, ``no_fit`` when it names none or only unknown
ones, ``failed`` when the answer leaves it out, so a note missing from the answer keeps the links
it had. The model may propose a concept for an activity none covers; code's guard decides
whether it goes live, unconfirmed.

Differences: the install's own local model answers a schema-checked JSON object (``links`` and
``proposed``), where the source project asks a detached Claude session for free JSON; a note whose source
cannot be read is judged on its text alone, as in the source project.
"""

from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field, JsonValue, ValidationError

from anamnema.archive_models import canonical, digest
from anamnema.concepts import CONFIRMED, Vocabulary
from anamnema.graph_store import GraphStore
from anamnema.lesson_writer import Proposal, ProposedConcept, checked_proposals
from anamnema.llama_provider import LlamaProvider
from anamnema.memory_sources import SourceLookup
from anamnema.setup_config import Nonempty, SetupError, StrictModel
from anamnema.speech import scrub
from anamnema.speech_policy import SpeechPolicy

LINKED, NO_FIT, FAILED, PENDING = "linked", "no_fit", "failed", "pending"


class ConceptLinkPolicy(StrictModel):
    """the source project's linker settings, for the install's own model."""

    link_kinds: tuple[Nonempty, ...]
    batch: Annotated[int, Field(gt=0)]
    source_rows: Annotated[int, Field(ge=0)]
    row_characters: Annotated[int, Field(gt=0)]
    answer_tokens: Annotated[int, Field(gt=0)]
    max_reason_characters: Annotated[int, Field(gt=0)]
    instructions: Nonempty
    propose_instructions: Nonempty
    proposal_alias_min_characters: Annotated[int, Field(gt=0)]
    model_options: dict[str, JsonValue]
    # The same call checks the kind of a decision or rule note against its rows: the
    # assistant's proposal filed as the owner's decision was the commonest wrong kind.
    kind_check_instructions: str = ""
    source: str = ""


def concept_link_policy(path: Path | None = None) -> ConceptLinkPolicy:
    """The packaged linker policy, or an explicit replacement."""
    try:
        text = (
            path.read_text(encoding="utf-8")
            if path
            else files("anamnema").joinpath("config/concept_links.json").read_text(encoding="utf-8")
        )
        return ConceptLinkPolicy.model_validate_json(text)
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError(f"invalid concept link policy ({type(exc).__name__})") from exc


CHECKED_KINDS = ("decision", "rule")
RIGHT_KINDS = ("design", "outcome", "fact", "principle", "open", "cause", "failure", "decision")


class KindCheck(StrictModel):
    """A decision or rule note's right kind, as its rows show it."""

    kind: str
    why: str = ""


class LinkAnswer(StrictModel):
    """The model's answer: concept ids per note label, and any proposed concepts."""

    links: dict[str, tuple[str, ...]]
    proposed: dict[str, ProposedConcept] = {}
    kinds: dict[str, KindCheck] = {}


@dataclass
class Links:
    """One linking call: the links per judged note, every note's state, and the proposals."""

    bindings: dict[str, list[str]]
    states: list[dict[str, str]]
    proposals: list[Proposal] = field(default_factory=list[Proposal])
    rejected: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    model: str = ""
    # Decision and rule notes whose rows show another kind: id, was, kind, reason.
    kinds: list[dict[str, str]] = field(default_factory=list[dict[str, str]])


class ConceptLinker:
    """One call per batch; labels in the prompt, real ids only in code."""

    def __init__(
        self, provider: LlamaProvider, policy: ConceptLinkPolicy, speech: SpeechPolicy
    ) -> None:
        self.provider, self.policy, self.speech = provider, policy, speech
        self.model = str(provider.identity.get("alias") or digest(provider.identity))

    def prompt(
        self, notes: list[dict[str, Any]], rows: dict[str, list[str]], vocabulary: Vocabulary
    ) -> str:
        """Instructions, the concept list, then each note whole with its candidates and rows."""
        concepts: list[JsonValue] = [
            f"{c.id}{' (unconfirmed)' if c.status != CONFIRMED else ''}: {c.definition}"
            for c in sorted(vocabulary.concepts.values(), key=lambda c: c.id)
        ]
        listed: list[JsonValue] = [
            {
                "label": f"n{i}",
                "kind": str(note.get("kind") or ""),
                "text": str(note["text"]),
                "candidates": [*sorted(vocabulary.named_in(str(note["text"]).lower()))],
                "source_rows": list[JsonValue](rows.get(str(note["id"]), [])),
            }
            for i, note in enumerate(notes, 1)
        ]
        payload: dict[str, JsonValue] = {"concepts": concepts, "notes": listed}
        return (
            self.policy.instructions
            + "\n"
            + self.policy.propose_instructions
            + "\n"
            + (
                self.policy.kind_check_instructions + "\n"
                if self.policy.kind_check_instructions
                else ""
            )
            + scrub(canonical(payload).decode("utf-8"), self.speech)[0]
        )

    def link(
        self,
        notes: list[dict[str, Any]],
        rows: dict[str, list[str]],
        vocabulary: Vocabulary,
        decided: dict[str, str],
    ) -> Links:
        """Judge one batch; an answer that is not the schema writes nothing and raises."""
        if not 1 <= len(notes) <= self.policy.batch:
            raise SetupError("concept link batch is empty or exceeds the configured batch")
        body: dict[str, JsonValue] = {
            **self.policy.model_options,
            "model": str(self.provider.identity["alias"]),
            "stream": False,
            "max_tokens": self.policy.answer_tokens,
            "messages": [{"role": "user", "content": self.prompt(notes, rows, vocabulary)}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"schema": LinkAnswer.model_json_schema()},
            },
        }
        try:
            answer = LinkAnswer.model_validate_json(self.provider.generate(body))
        except ValidationError as exc:
            raise SetupError("concept linker returned an invalid structured answer") from exc
        proposals, rejected = checked_proposals(
            answer.proposed, vocabulary, decided, self.policy.proposal_alias_min_characters
        )
        known = set(vocabulary.concepts) | {p.concept.id for p in proposals}
        kinds = kind_checks(answer, notes)
        return Links(*self._states(notes, answer, known), proposals, rejected, self.model, kinds)

    def _states(
        self, notes: list[dict[str, Any]], answer: LinkAnswer, known: set[str]
    ) -> tuple[dict[str, list[str]], list[dict[str, str]]]:
        cut = self.policy.max_reason_characters
        bindings: dict[str, list[str]] = {}
        states: list[dict[str, str]] = []
        for i, note in enumerate(notes, 1):
            identity, named = str(note["id"]), answer.links.get(f"n{i}")
            if named is None:
                states.append({"note": identity, "state": FAILED, "reason": "not in the answer"})
                continue
            found = sorted({c for c in named if c in known})
            bindings[identity] = found
            if found:
                states.append({"note": identity, "state": LINKED, "reason": ", ".join(found)[:cut]})
            elif named:
                unknown = ", ".join(sorted(set(named)))
                reason = f"only unknown concepts: {unknown}"[:cut]
                states.append({"note": identity, "state": NO_FIT, "reason": reason})
            else:
                reason = "judged: no concept applies"
                states.append({"note": identity, "state": NO_FIT, "reason": reason})
        return bindings, states


def kind_checks(answer: LinkAnswer, notes: list[dict[str, Any]]) -> list[dict[str, str]]:
    """The answer's kind corrections kept: a note it was shown, of a checked kind, moved to a
    different known kind."""
    found: list[dict[str, str]] = []
    for i, note in enumerate(notes, 1):
        check = answer.kinds.get(f"n{i}")
        was = str(note.get("kind") or "")
        if check is None or was not in CHECKED_KINDS:
            continue
        if check.kind in RIGHT_KINDS and check.kind != was:
            found.append(
                {"id": str(note["id"]), "was": was, "kind": check.kind, "reason": check.why}
            )
    return found


def source_rows(
    sources: SourceLookup | None,
    store: GraphStore,
    instance: str,
    note: str,
    policy: ConceptLinkPolicy,
) -> list[str]:
    """A note's cited rows first, "speaker: text", each cut to ``row_characters``; none when
    the source cannot be read (the note is still judged, the source project ``_rows``)."""
    if sources is None or policy.source_rows == 0:
        return []
    try:
        opened = sources.open_note(store, instance, note)
    except SetupError:
        return []
    found = opened.get("rows")
    rows = [r for r in found if isinstance(r, dict)] if isinstance(found, list) else []
    ordered = sorted(rows, key=lambda r: not r.get("cited"))[: policy.source_rows]
    return [
        f"{r.get('speaker') or 'unknown'}: {str(r.get('text') or '')[: policy.row_characters]}"
        for r in ordered
    ]
