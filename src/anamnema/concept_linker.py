"""The note-to-concept linker: which activities each advice note matters before.

A batch of advice notes (``link_kinds``) goes to the model under short
labels (n1, n2, ...; real ids are mapped back in code), each note whole, with code's candidates
(the concepts whose aliases its words name) and its cited source rows. Every judged note gets a
link state: ``linked`` to the known concepts named, ``no_fit`` when it names none or only unknown
ones, ``failed`` when the answer leaves it out, so a note missing from the answer keeps the links
it had. The model may propose a concept for an activity none covers; code's guard decides
whether it goes live, unconfirmed.

Differences: the install's own local model answers a schema-checked JSON object (``links`` and
``proposed``); a note whose source cannot be read is judged on its text alone."""

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field, JsonValue

from anamnema.archive_models import canonical, digest
from anamnema.concepts import CONFIRMED, Vocabulary
from anamnema.graph_store import GraphStore
from anamnema.lesson_writer import Proposal, ProposedConcept, checked_proposals, fitting_pages
from anamnema.llama_provider import structured
from anamnema.memory_sources import SourceLookup
from anamnema.model_provider import Provider
from anamnema.setup_config import Nonempty, SetupError, StrictModel, load_policy
from anamnema.speech import scrub
from anamnema.speech_policy import SpeechPolicy

LINKED, NO_FIT, FAILED, PENDING = "linked", "no_fit", "failed", "pending"


class ConceptLinkPolicy(StrictModel):
    """The linker settings, for the install's own model."""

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
    # The most UTF-8 bytes one linking prompt may take, everything rendered. A concept list that
    # does not fit is judged in pages (``ConceptLinker.link``); it may not pass the judge's own
    # input limit. Optional, so an older operator file still loads.
    max_prompt_bytes: Annotated[int, Field(gt=0)] = 60000


def concept_link_policy(path: Path | None = None) -> ConceptLinkPolicy:
    """The packaged linker policy, or an explicit replacement."""
    return load_policy(
        ConceptLinkPolicy, "concept_links.json", path, "invalid concept link policy ({kind})"
    )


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

    def __init__(self, provider: Provider, policy: ConceptLinkPolicy, speech: SpeechPolicy) -> None:
        limit = getattr(provider, "max_input_bytes", None)
        if isinstance(limit, int) and policy.max_prompt_bytes > limit:
            raise SetupError(
                f"concept link prompt budget {policy.max_prompt_bytes} is over the judge's input "
                f"limit of {limit}"
            )
        self.provider, self.policy, self.speech = provider, policy, speech
        self.model = str(provider.identity.get("alias") or digest(provider.identity))

    def prompt(
        self,
        notes: list[dict[str, Any]],
        rows: dict[str, list[str]],
        vocabulary: Vocabulary,
        named: Vocabulary | None = None,
    ) -> str:
        """Instructions, the concept list, then each note whole with its candidates and rows.

        ``vocabulary`` is the concepts shown (a page of them); a note's candidates are the shown
        concepts its words name in ``named`` (the whole list), or in ``vocabulary``.
        """
        concepts: list[JsonValue] = [
            f"{c.id}{' (unconfirmed)' if c.status != CONFIRMED else ''}: {c.definition}"
            for c in sorted(vocabulary.concepts.values(), key=lambda c: c.id)
        ]
        listed: list[JsonValue] = [
            {
                "label": f"n{i}",
                "kind": str(note.get("kind") or ""),
                "text": str(note["text"]),
                "candidates": [
                    *sorted(
                        c
                        for c in (named or vocabulary).named_in(str(note["text"]).lower())
                        if c in vocabulary.concepts
                    )
                ],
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
        pages = self.pages(notes, rows, vocabulary)
        if len(pages) > 1:
            return self._paged(notes, rows, vocabulary, decided, pages)
        answer = structured(
            self.provider,
            (self.prompt(notes, rows, vocabulary)),
            LinkAnswer,
            (self.policy.model_options, self.policy.answer_tokens),
            "concept linker",
        )
        proposals, rejected = checked_proposals(
            answer.proposed, vocabulary, decided, self.policy.proposal_alias_min_characters
        )
        known = set(vocabulary.concepts) | {p.concept.id for p in proposals}
        kinds = kind_checks(answer, notes)
        return Links(*self._states(notes, answer, known), proposals, rejected, self.model, kinds)

    def pages(
        self, notes: list[dict[str, Any]], rows: dict[str, list[str]], vocabulary: Vocabulary
    ) -> list[Vocabulary]:
        """The concept list cut into pages whose rendered prompts each fit the budget; one page
        when the whole list fits. Concepts go in id order, each page as full as it can be.

        Raises:
            JudgePromptError: When the notes with no concept, or with one concept alone, pass the
                budget: such a page can never fit, so nothing is judged.
        """
        budget = self.policy.max_prompt_bytes

        def size(ids: list[str]) -> int:
            page = replace(vocabulary, concepts={i: vocabulary.concepts[i] for i in ids})
            return len(self.prompt(notes, rows, page, vocabulary).encode("utf-8"))

        ordered = sorted(vocabulary.concepts)
        cut = fitting_pages(
            len(ordered),
            lambda page: size([ordered[i] for i in page]),
            budget,
            ("concept link", "concept"),
        )
        return [
            replace(
                vocabulary, concepts={ordered[i]: vocabulary.concepts[ordered[i]] for i in page}
            )
            for page in cut
        ]

    def _paged(
        self,
        notes: list[dict[str, Any]],
        rows: dict[str, list[str]],
        vocabulary: Vocabulary,
        decided: dict[str, str],
        pages: list[Vocabulary],
    ) -> Links:
        """One call per page, then one outcome per note from every page's answer.

        A note is linked to the existing concepts any page named for it; a proposal for it counts
        only when no page named an existing concept and every page that proposed for it proposed
        the same one, checked against the whole list and the review's decisions. A note missing
        from any page's answer, or given conflicting proposals, is failed, never no_fit, and keeps
        the links it had. A kind correction is kept only when every page that made one agrees.
        A page that cannot be judged fails the whole batch: nothing is written from part of it.
        """
        answers = [
            structured(
                self.provider,
                self.prompt(notes, rows, page, vocabulary),
                LinkAnswer,
                (self.policy.model_options, self.policy.answer_tokens),
                "concept linker",
            )
            for page in pages
        ]
        cut = self.policy.max_reason_characters
        existing = set(vocabulary.concepts)
        proposed: dict[str, ProposedConcept] = {}
        conflicting: set[str] = set()
        for answer in answers:
            for name, item in answer.proposed.items():
                if name in proposed and proposed[name] != item:
                    conflicting.add(name)
                proposed.setdefault(name, item)
        accepted, rejected = checked_proposals(
            {n: p for n, p in proposed.items() if n not in conflicting},
            vocabulary,
            decided,
            self.policy.proposal_alias_min_characters,
        )
        rejected += [
            {"id": name, "problems": ["proposed differently on different pages"]}
            for name in sorted(conflicting)
        ]
        allowed = {p.concept.id for p in accepted}
        bindings: dict[str, list[str]] = {}
        states: list[dict[str, str]] = []
        used: set[str] = set()
        for i, note in enumerate(notes, 1):
            identity, label = str(note["id"]), f"n{i}"
            named = [answer.links.get(label) for answer in answers]
            if any(n is None for n in named):
                states.append(
                    {"note": identity, "state": FAILED, "reason": "not in every page's answer"}
                )
                continue
            said = {c for n in named for c in n or ()}
            found = sorted(said & existing)
            if found:
                bindings[identity] = found
                states.append({"note": identity, "state": LINKED, "reason": ", ".join(found)[:cut]})
                continue
            fresh = said - existing
            if len(fresh) > 1 or (fresh and not fresh <= allowed):
                reason = "conflicting or refused proposals across pages"
                states.append({"note": identity, "state": FAILED, "reason": reason})
                continue
            if fresh:
                bindings[identity] = sorted(fresh)
                used |= fresh
                states.append(
                    {"note": identity, "state": LINKED, "reason": ", ".join(sorted(fresh))[:cut]}
                )
                continue
            bindings[identity] = []
            states.append(
                {
                    "note": identity,
                    "state": NO_FIT,
                    "reason": "judged on every page: no concept applies",
                }
            )
        kinds = _agreed_kinds([kind_checks(answer, notes) for answer in answers])
        return Links(
            bindings,
            states,
            [p for p in accepted if p.concept.id in used],
            rejected,
            self.model,
            kinds,
        )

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


def _agreed_kinds(pages: list[list[dict[str, str]]]) -> list[dict[str, str]]:
    """The kind corrections the pages agree on: a note corrected to one kind by every page that
    corrected it; one corrected to different kinds is left as it is."""
    seen: dict[str, dict[str, str]] = {}
    split: set[str] = set()
    for checks in pages:
        for check in checks:
            first = seen.setdefault(check["id"], check)
            if first["kind"] != check["kind"]:
                split.add(check["id"])
    return [check for note, check in seen.items() if note not in split]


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
    the source cannot be read."""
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
