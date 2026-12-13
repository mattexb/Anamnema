"""Strict entity/card operations shared by CLI and authenticated HTTP, with one owner boundary."""

from typing import Annotated, Any, Literal, Self

from pydantic import Field, model_validator

from anamnema.card_graph import CardGraph
from anamnema.card_moves import CardMoves
from anamnema.entity_questions import EntityQuestions
from anamnema.setup_config import Nonempty, StrictModel


class EntityRequest(StrictModel):
    """No model-generated identity can silently become an explicit confirmed entity."""

    operation: Literal[
        "status", "create", "confirm", "drop", "undrop", "link", "pin", "unpin", "settle", "unlink"
    ]
    name: Nonempty
    reason: Nonempty | None = None
    kind: Nonempty | None = None
    note: Nonempty | None = None
    pinned: bool | None = None
    # With settle: the ambiguous name the note used, now known to mean ``name``.
    spoken: Nonempty | None = None
    # With link: the lesson this note on ``name``'s card is the exception to; it comes beside
    # that lesson whenever the lesson is delivered for an action that names ``name``.
    exception_to: Nonempty | None = None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        """Reject incomplete or unrelated arguments rather than guessing a destructive action."""
        if self.operation != "status" and self.reason is None:
            raise ValueError("entity mutation needs a reason")
        if (self.operation == "create") != (self.kind is not None):
            raise ValueError("only create requires entity kind")
        if (self.operation in ("link", "pin", "unpin", "settle", "unlink")) != (
            self.note is not None
        ):
            raise ValueError("only link, pin, unpin, settle or unlink requires a note")
        if (self.operation == "settle") != (self.spoken is not None):
            raise ValueError("only settle names the ambiguous spoken name")
        if self.pinned is not None and self.operation != "link":
            raise ValueError("only a link accepts a pin flag")
        if self.exception_to is not None and self.operation != "link":
            raise ValueError("only a link names the rule its note is an exception to")
        return self


class CardRequest(StrictModel):
    """Reading does not implicitly invoke generation; rebuild is an explicit operation."""

    name: Nonempty
    page: Annotated[int, Field(gt=0)] = 1
    rebuild: bool = False
    operation: Literal["read", "promote", "demote", "forget"] = "read"
    statement: Nonempty | None = None
    reason: Nonempty | None = None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        """Manual decisions cannot accidentally invoke generation or pagination."""
        if self.operation == "read":
            if self.statement is not None or self.reason is not None:
                raise ValueError("card read does not accept statement or reason")
        elif self.statement is None or self.reason is None or self.rebuild or self.page != 1:
            raise ValueError("card move needs statement/reason without rebuild or pagination")
        return self


def _decision_marks(request: EntityRequest) -> dict[str, Any]:
    """The note and its new state that a pin, unpin, settle or unlink adds to its result."""
    if request.operation in ("pin", "unpin"):
        return {"note": request.note, "pinned": request.operation == "pin"}
    if request.operation in ("settle", "unlink"):
        return {
            "note": request.note,
            "settled" if request.operation == "settle" else "unlinked": True,
        }
    return {}


def entity_operation(graph: CardGraph, instance: str, request: EntityRequest) -> dict[str, Any]:
    """Accountable manual lifecycle operations, including retirement and restoration history."""
    reason = request.reason or ""
    if request.operation == "create":
        graph.create(instance, request.name, request.kind or "", reason)
    elif request.operation in ("confirm", "drop", "undrop"):
        graph.decide(instance, request.name, request.operation, reason)
    elif request.operation == "link":
        graph.link(
            instance,
            request.name,
            request.note or "",
            reason,
            request.pinned,
            request.exception_to,
        )
    elif request.operation in ("pin", "unpin"):
        graph.pin(instance, request.name, request.note or "", reason, request.operation == "pin")
    elif request.operation == "settle":
        EntityQuestions(graph.store).settle(
            instance, request.note or "", request.spoken or "", request.name, reason
        )
    elif request.operation == "unlink":
        EntityQuestions(graph.store).refuse(instance, request.note or "", request.name, reason)
    result: dict[str, Any] = {
        "entity": graph.entity(instance, request.name),
        "history": graph.history(instance, request.name),
    }
    result.update(_decision_marks(request))
    return result


def card_operation(graph: CardGraph, instance: str, request: CardRequest) -> dict[str, Any]:
    """A card read, or one move of a card line; a rebuild goes by ``build-cards``, on the
    service's own card model, and the route refuses one before this runs."""
    if request.operation != "read":
        moves = CardMoves(graph)
        if request.operation == "forget":
            return moves.forget(
                instance, request.name, request.statement or "", request.reason or ""
            )
        return moves.move(
            instance,
            request.name,
            request.statement or "",
            request.reason or "",
            request.operation == "promote",
        )
    return graph.card(instance, request.name, request.page)
