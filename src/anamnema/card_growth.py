"""A card grows in the dialogue: a closing ``fact(<name>): ...`` line joins the card it names.

Ported from the source project (7b8d1c9, alignment feature 6, 2026-11-28): ``entity_growth.py`` (
common ground grows turn by turn). The assistant closes a turn with
``fact(<name>): ...``; the capture stores the line as a note, and this module decides what it
does to the card. One judge call reads the owner's words of that turn and the card's lines: a
fact the owner did not say stays a plain note (a marked line is the assistant's claim); a fact a
card line already holds adds a repeat under that line's first sound note, and no line; anything
else joins the card by its rating, the other lines untouched. The whole card is rewritten only by
a rebuild, never from one sentence.

An unknown or shared name, or a secret, reaches no card; a hand-moved or who-it-is line is never
displaced; a clash keeps both. A name with no card gets one when the owner said the fact and the
judge calls it a person, place, company or machine (``grow_kinds``); a person named by one word
makes none. A card named by a first name takes the surname when the judge reads the same person;
the old name stays a spoken name. A failure here leaves the note stored and plain.

Differences from the source project: the judge is Anamnema's native judge (``--growth-judge-config``),
never an implicit runner; a repeat is an occurrence under the line's note as any repeat in
Anamnema, which marks its card for a rebuild (Anamnema never shows a card older than its
evidence); no ``live`` marker is needed, since extraction never reads marked lines.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any, cast

from pydantic import Field, ValidationError

from anamnema.card_graph import CardGraph
from anamnema.card_growth_store import GrowthStore
from anamnema.card_policy import CardPolicy
from anamnema.card_rating import CardRanker
from anamnema.entity_link_graph import EntityLinkGraph
from anamnema.graph_store import GraphStore
from anamnema.marked_capture import CaptureMark
from anamnema.native_judge import NativeJudge
from anamnema.setup_config import SetupError, StrictModel
from anamnema.speech import scrub
from anamnema.speech_policy import SpeechPolicy

LOGGER = logging.getLogger(__name__)

FACT = "fact"
JOINED, REPEATED, NOT_SAID = "joined", "repeated", "not_said"
UNKNOWN_NAME, SECRET, NO_CARD = "unknown", "secret", "no_card"
# A repeat the store refused (its note left active meanwhile): the line stays a plain note.
KEPT_PLAIN = "kept_plain"
PERSON = "person"
SAME_PERSON = "same"


class GrowthMark(StrictModel):
    """The judge's reading of one marked fact."""

    mark: str
    said: bool
    same: str = ""
    clashes: str = ""
    kind: str = ""


class GrowthAnswer(StrictModel):
    """Every marked fact of the turn, judged."""

    marks: tuple[GrowthMark, ...] = Field(max_length=256)


class GrowthPolicy(StrictModel):
    """the source project ``grow_instructions``, ``grow_kinds`` and ``grow_person_words``."""

    source: str
    instructions: str
    kinds: tuple[str, ...]
    person_words: int = Field(ge=1)


def growth_policy(path: Path | None = None) -> GrowthPolicy:
    """The packaged growth policy, or an explicit replacement."""
    try:
        raw = (
            path.read_text(encoding="utf-8")
            if path
            else files("anamnema").joinpath("config/growth.json").read_text(encoding="utf-8")
        )
        return GrowthPolicy.model_validate_json(raw)
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError(f"invalid growth policy ({type(exc).__name__})") from exc


@dataclass(frozen=True)
class Turn:
    """The owner's prompt that opened the turn."""

    record: str
    words: str


@dataclass(frozen=True)
class Claim:
    """One marked line to judge, with the card it names."""

    mark: CaptureMark
    note: str
    lines: list[dict[str, Any]]
    entity: str
    new: bool = False
    short: str = ""


def prompt(policy: GrowthPolicy, turn: Turn, claims: Sequence[Claim]) -> str:
    """The instructions, the owner's words, and each line beside its card."""
    blocks: list[str] = []
    for number, claim in enumerate(claims, 1):
        lines = [f"  l{i} {line['text']}" for i, line in enumerate(claim.lines, 1)]
        state = " (no card yet)" if claim.new else ""
        if claim.short:
            state = f" (no card yet; it may be the card {claim.short} below)"
        blocks.append(
            f"[m{number}] about {claim.entity}{state}: {claim.mark.text}\n"
            + ("\n".join(lines) or "  (the card has no lines)")
        )
    return (
        f"{policy.instructions}\n\nThe person's words this turn:\n{turn.words}\n\n"
        + "\n\n".join(blocks)
    )


def labelled(lines: list[dict[str, Any]], label: str) -> dict[str, Any] | None:
    """The card line the judge named, ``l1`` being the first."""
    number = label[1:]
    if label.startswith("l") and number.isdigit() and 0 < int(number) <= len(lines):
        return lines[int(number) - 1]
    return None


def _movable(line: dict[str, Any]) -> bool:
    """A line the rating placed: not moved by hand, not a who-it-is line."""
    return not line.get("moved") and line.get("who") is False


def _score(line: dict[str, Any]) -> float:
    return float(line.get("score") or 0.0)


def place(lines: list[dict[str, Any]], score: float, front: int) -> dict[str, Any]:
    """Where a new line with this score goes: its page, its rank, and the line it takes off page
    one when the page is full. Only the lowest-rated movable line leaves, and never a word of it
    changes; a line that beats none goes to the facts (the source project ``place``)."""
    first = [line for line in lines if line["page"] == 1]
    later = [line for line in lines if line["page"] != 1]
    movable = [line for line in first if _movable(line)]
    weakest = min(movable, key=_score, default=None)
    on_front = len(first) < front or (weakest is not None and score > _score(weakest))
    demote = weakest["id"] if on_front and len(first) >= front and weakest else None
    region = movable if on_front else later
    below = [line["rank"] for line in region if _score(line) < score]
    if below:
        rank = min(below)
    else:
        ahead = first if on_front else lines
        rank = max((line["rank"] for line in ahead), default=-1) + 1
    return {"front": on_front, "rank": rank, "demote": demote}


def sound_note(line: dict[str, Any]) -> str | None:
    """The line's first note a repeat may sit under: active and not in doubt."""
    for note in line["notes"]:
        if note.get("id") and note.get("status") == "active" and not note.get("wrong_open"):
            return str(note["id"])
    return None


def holders(roster: list[dict[str, Any]], name: str) -> list[str]:
    """Every entity this name means: its own name first, else its spoken names."""
    wanted = name.lower()
    exact = [str(e["name"]) for e in roster if str(e["name"]).lower() == wanted]
    if exact:
        return exact
    return [str(e["name"]) for e in roster if wanted in {a.lower() for a in _aliases(e)}]


def _aliases(entity: dict[str, Any]) -> list[str]:
    """An entity's spoken names as text."""
    raw: object = entity.get("aliases") or []
    return [str(a) for a in cast(list[object], raw)] if isinstance(raw, (list, tuple)) else []


def short_card(roster: list[dict[str, Any]], name: str) -> str:
    """The one person card named by this full name's first word alone, or nothing."""
    words = name.split()
    if len(words) < 2:
        return ""
    found = [
        str(e["name"])
        for e in roster
        if str(e["name"]).lower() == words[0].lower() and e.get("type") == PERSON
    ]
    return found[0] if len(found) == 1 else ""


class CardGrowth:
    """Applies one turn's marked fact lines to the cards they name."""

    def __init__(
        self,
        store: GraphStore,
        judge: NativeJudge,
        policies: tuple[CardPolicy, GrowthPolicy, SpeechPolicy],
        instance: str,
    ) -> None:
        self.store, self.judge, self.instance = store, judge, instance
        self.cards_policy, self.policy, self.speech = policies
        self.cards = CardGraph(store, self.cards_policy)
        self.growth = GrowthStore(store)
        self._made: set[str] = set()

    def _roster(self) -> list[dict[str, Any]]:
        from anamnema.entity_link_policy import entity_link_policy

        links = EntityLinkGraph(self.store, entity_link_policy())
        return [e.model_dump() for e in links.roster(self.instance)]

    def claims(
        self, marks: Sequence[CaptureMark], stored: set[str], kinds: dict[str, str]
    ) -> tuple[list[Claim], list[dict[str, Any]]]:
        """The lines to judge, and what became of those that never reach the judge."""
        roster = self._roster()
        claims: list[Claim] = []
        settled: list[dict[str, Any]] = []
        for mark in marks:
            if not mark.entity or mark.id not in stored or kinds.get(mark.marker) != FACT:
                continue
            if scrub(mark.text, self.speech)[1]:
                settled.append({"note": mark.id, "entity": mark.entity, "outcome": SECRET})
                continue
            found = holders(roster, mark.entity)
            if len(found) > 1:
                settled.append({"note": mark.id, "entity": mark.entity, "outcome": UNKNOWN_NAME})
            elif found:
                lines = self.growth.lines(self.instance, found[0])
                claims.append(Claim(mark, mark.id, lines, found[0]))
            else:
                short = short_card(roster, mark.entity)
                lines = self.growth.lines(self.instance, short) if short else []
                claims.append(Claim(mark, mark.id, lines, mark.entity, new=True, short=short))
        return claims, settled

    def _take_surname(self, claim: Claim) -> bool:
        """The first-name card is this person: it takes the full name. False when the store
        refused it (the full name taken, a dropped one included, or the old one gone): that
        claim makes no card and the turn goes on."""
        if claim.entity in self._made:
            return True
        try:
            self.growth.rename(self.instance, claim.short, claim.entity)
            self.growth.set_aliases(self.instance, claim.entity, claim.entity.split(), [])
        except SetupError:
            return False
        self._made.add(claim.entity)
        return True

    def _create(self, claim: Claim, kind: str) -> bool:
        """The card a new name needs: true when it exists."""
        words = claim.entity.split()
        if kind not in self.policy.kinds:
            return False
        if kind == PERSON and len(words) < self.policy.person_words:
            return False
        if claim.entity in self._made:
            return True
        try:
            self.cards.create(self.instance, claim.entity, kind, "named in the dialogue")
        except SetupError:
            # A taken or dropped name makes no card: that claim only (the source project: nothing made).
            return False
        if kind == PERSON:
            self.growth.set_aliases(self.instance, claim.entity, words, [])
        self._made.add(claim.entity)
        return True

    def _join(self, claim: Claim, turn: Turn, clash: dict[str, Any] | None) -> dict[str, Any]:
        """Link the note and put its line on the card, by its rating."""
        name = claim.entity
        why = f"said in the dialogue, record {turn.record}"
        if clash is not None:
            why += f"; clashes with the line: {clash['text']}"
        current = self.growth.current(self.instance, name) or not self.growth.lines(
            self.instance, name
        )
        try:
            self.cards.link(self.instance, name, claim.note, why)
        except SetupError:
            # The link was refused: the line reaches no card (the source project: unknown for that line).
            return {"note": claim.note, "entity": name, "outcome": UNKNOWN_NAME}
        behind = [n for n in self.cards.inputs(self.instance, name).notes if n["id"] == claim.note]
        ranker = CardRanker(self.cards_policy, self.store.settings.rating, datetime.now(UTC))
        score = ranker.line_score(behind)
        lines = self.growth.lines(self.instance, name)
        spot = place(lines, score, self.cards_policy.front)
        line = {"text": claim.mark.text, "note": claim.note, "score": score, **spot}
        self.growth.insert_line(self.instance, name, line, keep_current=current)
        return {
            "note": claim.note,
            "entity": name,
            "outcome": JOINED,
            "front": spot["front"],
            "clash": clash["text"] if clash else None,
            "new_card": claim.new,
        }

    def _repeat(self, claim: Claim, target: str, model: str) -> bool:
        """The captured note is a repeat of the line's note: one occurrence under it. False when
        the store refused it, so the line stays a plain note."""
        try:
            self.growth.add_repeat(self.instance, claim.note, target, model)
        except SetupError:
            return False
        return True

    def apply(
        self, turn: Turn, marks: Sequence[CaptureMark], stored: set[str], kinds: dict[str, str]
    ) -> list[dict[str, Any]]:
        """Every entity line of the turn, judged in one call and applied; what became of each."""
        claims, outcomes = self.claims(marks, stored, kinds)
        if not claims:
            return outcomes
        judged = self.judge.judge(prompt(self.policy, turn, claims), GrowthAnswer)
        model = ",".join(judged.models) or judged.identity
        verdicts = {
            int(m.mark[1:]) - 1: m
            for m in judged.answer.marks
            if m.mark.startswith("m") and m.mark[1:].isdigit()
        }
        counted: set[str] = set()
        for index, claim in enumerate(claims):
            outcomes.append(self._apply_claim(claim, verdicts.get(index), turn, model, counted))
        return outcomes

    def _apply_claim(
        self,
        claim: Claim,
        verdict: GrowthMark | None,
        turn: Turn,
        model: str,
        counted: set[str],
    ) -> dict[str, Any]:
        """What became of one entity line, given the judge's verdict on it (None when it gave
        none). ``counted`` holds the notes already given a repeat in this turn."""
        name = claim.entity
        if verdict is None or not verdict.said:
            return {"note": claim.note, "entity": name, "outcome": NOT_SAID}
        renamed = bool(claim.short) and verdict.kind == SAME_PERSON
        if renamed and not self._take_surname(claim):
            return {"note": claim.note, "entity": name, "outcome": NO_CARD}
        if not renamed and claim.new and not self._create(claim, verdict.kind):
            return {"note": claim.note, "entity": name, "outcome": NO_CARD}
        lines = claim.lines if renamed or not claim.new else []
        same = labelled(lines, verdict.same)
        if same is None:
            return self._join(claim, turn, labelled(lines, verdict.clashes))
        target = sound_note(same)
        if target is not None and target not in counted:
            counted.add(target)
            if not self._repeat(claim, target, model):
                return {"note": claim.note, "entity": name, "outcome": KEPT_PLAIN}
        return {"note": claim.note, "entity": name, "outcome": REPEATED}


def grow(
    growth: CardGrowth | None,
    turn: Turn | None,
    marks: Sequence[CaptureMark],
    stored: Sequence[str],
    kinds: dict[str, str],
) -> list[dict[str, Any]]:
    """The turn's entity lines onto their cards; never fails the capture, since the notes are
    stored already and a line that cannot be applied stays a plain note."""
    if growth is None or not any(m.entity for m in marks):
        return []
    if turn is None:
        LOGGER.info("card growth skipped: the turn has no owner prompt")
        return []
    try:
        return growth.apply(turn, marks, set(stored), kinds)
    except SetupError as exc:
        LOGGER.warning("card growth deferred, the notes stay plain: %s", exc)
        return [{"deferred": str(exc)}]
