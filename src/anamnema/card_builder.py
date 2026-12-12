"""Rebuild cards from current linked evidence and never commit stale model output."""

import logging
from datetime import UTC, datetime
from typing import Any

from anamnema.card_graph import CardGraph
from anamnema.card_rating import CardRanker
from anamnema.card_writer import CardWriter
from anamnema.graph_store import MemoryConflict
from anamnema.memory_rating import effective_trust, rating_of
from anamnema.setup_config import SetupError
from anamnema.web_notes import ACTIVE

LOGGER = logging.getLogger(__name__)


class CardBuilder:
    """A rebuild failure leaves a visible pending revision, not a previously generated card."""

    def __init__(self, graph: CardGraph, writer: CardWriter) -> None:
        self.graph, self.writer = graph, writer

    def draft(self, instance: str, name: str, revision: int | None = None) -> dict[str, Any]:
        """The model's card for the entity's current evidence, ranked and ready to commit, as
        JSON with the input revision it was made from; nothing is written.

        Raises:
            MemoryConflict: When ``revision`` is given and the entity is no longer at it.
        """
        inputs = self.graph.inputs(instance, name)
        made_from = int(inputs.entity["revision"])
        if revision is not None and made_from != revision:
            raise MemoryConflict("card inputs changed since the rebuild was asked; nothing applied")
        held = [note["id"] for note in inputs.notes if not self._eligible(note)]
        eligible = [note for note in inputs.notes if self._eligible(note)]
        ranker = CardRanker(self.graph.policy, self.graph.store.settings.rating, datetime.now(UTC))
        chosen = ranker.pick(name, eligible)
        card = self.writer.write(inputs.entity, chosen, inputs.moves)
        ranked = ranker.order(card.statements, chosen, inputs.moves)
        problems = [*card.problems]
        problems.extend(
            "manual move needs settlement: " + str(move["id"]) for move in ranked.unsettled
        )
        return {
            "revision": made_from,
            "lines": ranked.statements,
            "model": card.model,
            "unsettled": [str(move["id"]) for move in ranked.unsettled],
            "held_back": held,
            "problems": problems,
        }

    def rebuild(
        self, instance: str, name: str, draft: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Select and rate source-backed facts, then compare the input revision at commit; with
        ``draft``, commit that one, made earlier, only while the entity is still at its
        revision."""
        if draft is None:
            draft = self.draft(instance, name)
        self.graph.commit(
            instance,
            name,
            int(draft["revision"]),
            draft["lines"],
            draft["model"],
            tuple(draft["unsettled"]),
        )
        return {
            "entity": name,
            "status": "success",
            "statements": len(draft["lines"]),
            "held_back": draft["held_back"],
            "problems": draft["problems"],
            "model": draft["model"],
        }

    def _eligible(self, note: dict[str, Any]) -> bool:
        rating = rating_of(note, timed=False)
        settings = self.graph.store.settings.rating
        # A card rests on current notes only: a note no longer active (outdated, replaced) is
        # held back, so no card line pushes it.
        return (
            rating.status == ACTIVE
            and not rating.wrong_open
            and effective_trust(rating, settings) >= settings.floor
        )

    def refresh_for_check(self, instance: str, check: str) -> list[dict[str, Any]]:
        """Retry also runs for replayed checks, without counting the correction twice."""
        results: list[dict[str, Any]] = []
        for name in self.graph.affected(instance, check):
            entity = self.graph.entity(instance, name)
            if entity["status"] == "dropped":
                results.append({"entity": name, "status": "success", "skipped": "dropped"})
                continue
            if entity.get("card_valid") and entity.get("card_built_revision") == entity["revision"]:
                results.append({"entity": name, "status": "success", "rebuilt": False})
                continue
            try:
                results.append(self.rebuild(instance, name))
            except SetupError as exc:
                LOGGER.warning("card rebuild pending after correction: %s", exc)
                results.append(
                    {
                        "entity": name,
                        "status": "failed",
                        "rebuild_pending": True,
                        "reason": str(exc),
                    }
                )
        return results
