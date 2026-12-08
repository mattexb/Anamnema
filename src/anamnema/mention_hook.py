"""The hooks' side of first-mention cards: ask the service, keep the window's lists.

Ported from the source project (7b8d1c9, alignment feature 5, 2026-11-28): ``hooks.py``
``_first_mentions``. A name the owner writes always brings its card; the names in the assistant's
own actions share a budget of their own (``mention_cards_per_message`` at once,
``mention_cards_per_window`` in the window), so they never spend the owner's. A card that
cannot come (the service down or slow) is no failure of the hook: the notes still come.
"""

from pathlib import Path
from typing import Any, Protocol, cast

from anamnema.hook_session import load_session, record_cards
from anamnema.setup_config import SetupError


class Ask(Protocol):
    """The hooks' authenticated POST to the memory service."""

    def __call__(
        self, url: str, body: dict[str, Any], token: str, policy: Any, /
    ) -> dict[str, Any]: ...


class CardBudget(Protocol):
    """How many cards the assistant's own actions may bring."""

    @property
    def mention_cards_per_message(self) -> int: ...

    @property
    def mention_cards_per_window(self) -> int: ...


def first_mentions(
    text: str,
    path: Path,
    service: tuple[str, str, Ask, Any],
    budget: CardBudget | None,
) -> str | None:
    """The cards of entities first named in ``text`` in this context window, or None.

    ``service`` is the mentions route's url, the bearer, the POST and the hook's policy (its
    bounds); ``budget`` None is the owner's message, with no limit.
    """
    url, bearer, ask, policy = service
    state = load_session(path)
    room = None
    if budget is not None:
        left = budget.mention_cards_per_window - state.action_cards
        room = max(0, min(budget.mention_cards_per_message, left))
        if room == 0:
            return None
    body: dict[str, Any] = {
        "text": text,
        "brought": list(state.entity_cards),
        "asked": list(state.entity_asked),
        "room": room,
    }
    try:
        found = ask(url, body, bearer, policy)
    except SetupError:
        return None
    brought, asked = answer_names(found.get("brought")), answer_names(found.get("asked"))
    record_cards(path, brought, asked, own=budget is not None)
    context = found.get("context")
    return context if isinstance(context, str) and context else None


def answer_names(value: object) -> list[str]:
    """The names in a service answer's list; anything else is no name."""
    if not isinstance(value, list):
        return []
    return [item for item in cast(list[object], value) if isinstance(item, str)]
