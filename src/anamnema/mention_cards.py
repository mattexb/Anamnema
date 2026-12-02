"""First mention brings the card, once per context window.

Ported from the source project (7b8d1c9, alignment feature 5, 2026-11-28): ``entity_mentions.py`` and
``hooks.py`` ``_first_mentions``. Cards were built and rated but nothing brought one into a
session. The first time an entity's name or spoken name appears in the owner's message or in the
assistant's own action in this context window, its card's page one comes in; later mentions
bring nothing. A name several entities share brings no card: one line says it can mean either,
and the assistant asks who is meant. An unconfirmed entity never comes. The lists are per context
window and start over at a compaction (``window_hook``).

Differences from the source project: Anamnema has no identity ("self") entity type, so no entity is left
out for being the assistant itself; a card whose rebuild is pending is not shown and not counted
as brought, so its first mention after the rebuild brings it (Anamnema never returns a stale
card); ``card_line_floor`` is not ported, because the source project runs with it off since 2026-11-07 (a
card loads once and is the general context on its subject; a cut line was hidden for good).
"""

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

LOGGER = logging.getLogger(__name__)

# How a whole card's first line ends; the footer comes once when any whole card came.
CARD_HEADER_END = "(memory card, page one; each line rests on its notes):"
# Once under the cards of a message (the source project noise fix): a stale or wrong line is settled when
# it is met, a useless one moved, and a fact the person tells joins the card.
CARD_FOOTER = (
    "If a line of these cards is stale or wrong, settle it now, in this turn: read its notes' "
    "source (anamnema source --instance <you> --note <id>), then record a check (anamnema check "
    "--instance <you> --file <check.json>). A line useless when the name comes up: anamnema "
    "card --instance <you> --entity '<name>' --demote <line> --reason \"...\"; a fact the "
    'context shows to matter now: --promote <line> --reason "...". Not on page one: open the '
    "other pages (--page 2) before saying it is not known; a fact missing there too: anamnema "
    "remember --instance <you> --kind fact --entity '<name>' --text \"...\". The person tells "
    "you a fact about a "
    "card's subject, new or said again: end your closing message with a line fact(<name>): the "
    "fact, naming what it is about."
)
# The closing fact(<name>): line is read by the card growth of a capture (card_growth.py).
# A spoken name this short matches only in the case it is stored in, and a bare number never
# matches alone (the source project 2026-11-22: "npm run build" brought the NPM card, "2000" a VM).
SHORT_NAME = 4
# A message that is a slash command, or the harness's command wrapper, names nobody.
COMMAND_PREFIXES = ("/", "<command-")
UNCONFIRMED = "unconfirmed"

Roster = Callable[[], list[dict[str, Any]]]
CardOf = Callable[[str], list[dict[str, Any]] | None]


def _pattern(name: str) -> re.Pattern[str]:
    """A name as a whole word: not inside another word, path, address or file name ("Aura.db"
    and "AuraHomeLab" are not Aura; "Aura's" is). A short name keeps its case."""
    flags = 0 if len(name) <= SHORT_NAME else re.IGNORECASE
    return re.compile(rf"(?<![\w./@-]){re.escape(name)}(?![\w/@-]|\.\w)", flags)


def _spoken(name: str) -> str | None:
    """How a name is matched: short names as stored, others in lower case; a number, never."""
    if name.strip().isdigit():
        return None
    return name if len(name) <= SHORT_NAME else name.lower()


def mentioned(text: str, roster: list[dict[str, Any]]) -> tuple[list[str], dict[str, list[str]]]:
    """The entities the text names for sure, and the shared names it uses.

    Each shared name comes with every entity it can mean. A shared name is settled when the text
    also names one of its entities by its own name.
    """
    holders: dict[str, list[str]] = {}
    for entity in roster:
        if entity.get("status") == UNCONFIRMED:
            continue
        names = (str(entity["name"]), *(str(a) for a in entity.get("aliases") or ()))
        for spoken in {s for s in (_spoken(name) for name in names) if s}:
            holders.setdefault(spoken, []).append(str(entity["name"]))
    sure: list[str] = []
    shared: dict[str, list[str]] = {}
    for spoken, names in holders.items():
        if not _pattern(spoken).search(text):
            continue
        if len(names) == 1:
            sure.append(names[0])
        else:
            shared[spoken] = sorted(names)
    for spoken, names in list(shared.items()):
        if any(name in sure for name in names):
            del shared[spoken]
    return sorted(set(sure)), shared


@dataclass
class CardWindow:
    """What this context window already brought and asked, and how many cards may still come.

    ``room`` None is no limit: a name the owner writes always brings its card (the source project; companies
    included); the assistant's own actions share a
    budget of their own.
    """

    brought: list[str] = field(default_factory=list[str])
    asked: list[str] = field(default_factory=list[str])
    room: int | None = None


def _bring_cards(sure: list[str], card_of: CardOf, window: CardWindow) -> list[str] | None:
    """The card lines of the sure names not yet brought, within the room; None if a card fails."""
    lines: list[str] = []
    for name in sure:
        if name in window.brought or (window.room is not None and window.room <= 0):
            continue
        try:
            card = card_of(name)
        except Exception:
            LOGGER.warning("entity cards skipped: the card of %s did not come", name, exc_info=True)
            return None
        if card is None:
            continue  # its rebuild is pending: the next mention after it brings it
        window.brought.append(name)
        if card:
            window.room = None if window.room is None else window.room - 1
            lines.extend(card_lines(name, card))
    return lines


def mention_cards(text: str, roster: Roster, card_of: CardOf, window: CardWindow) -> str | None:
    """The cards of entities first named in this window, and the shared names to ask about.

    None when there is nothing new, the store cannot answer, or the window's room is spent. A
    store failure brings no cards and never breaks the hook (the source project).
    """
    if not text or text.startswith(COMMAND_PREFIXES):
        return None
    try:
        sure, shared = mentioned(text, roster())
    except Exception:
        LOGGER.warning("entity cards skipped: the roster did not come", exc_info=True)
        return None
    lines = _bring_cards(sure, card_of, window)
    if lines is None:
        return None
    if any(line.endswith(CARD_HEADER_END) for line in lines):
        lines.append(CARD_FOOTER)
    for spoken, names in shared.items():
        if spoken not in window.asked:
            window.asked.append(spoken)
            lines.append(
                f"'{spoken}' can mean {' or '.join(names)}: ask who is meant before using it."
            )
    return "\n".join(lines) or None


def card_lines(name: str, card: list[dict[str, Any]]) -> list[str]:
    """One card's page one as the hook shows it, and how to open the rest."""
    front = [line for line in card if line.get("front")]
    lines = [f"**{name}** {CARD_HEADER_END}"]
    lines.extend(
        f"- {s['text']} [{', '.join(list(s.get('notes') or [])[:3])}]"
        # The day of the newest note behind the line, and it says so: "as of" read as "true on
        # that day", which no note claims (the source project).
        + (f" (newest note {str(s['as_of'])[:10]})" if s.get("as_of") else "")
        + (f" (line {str(s['id'])[:8]})" if s.get("id") else "")
        for s in front
    )
    facts = len(card) - len(front)
    if facts:
        lines.append(
            f"{facts} more facts: anamnema card --instance <you> --entity '{name}' --page 2"
        )
    return lines
