"""Typed commands as service operations: the same handlers the command line ran.

Each request carries exactly its command's own arguments; the instance comes from the bearer.
A write needs a request id and commits with its receipt; a lookup only reads that receipt.
A read needs neither.
"""

from __future__ import annotations

import argparse
from typing import Any, Self

from pydantic import model_validator

from anamnema.concept_cli import run_concept
from anamnema.graph_store import GraphStore
from anamnema.memory_engine import MemoryEngine
from anamnema.memory_models import Correction, RewordRequest
from anamnema.merge_graph import MergeGraph
from anamnema.receipts import receipt_for, resolve
from anamnema.service_http import Delivery
from anamnema.setup_config import Nonempty, SetupError, StrictModel

ACTIONS = ("status", "show", "confirm", "fix", "merge", "drop")
DECISIONS = ACTIONS[2:]
CONCEPT = "concept"
UNMERGE = "unmerge"
REWORD = "reword"


class ConceptRequest(StrictModel):
    """``anamnema concept``'s arguments, one action per request."""

    status: bool = False
    show: str | None = None
    confirm: str | None = None
    fix: str | None = None
    merge: str | None = None
    drop: str | None = None
    into: str | None = None
    reason: str | None = None
    definition: str | None = None
    aliases: list[str] | None = None
    alias: list[str] | None = None
    write_suffixes: list[str] | None = None
    operators: list[str] | None = None

    @model_validator(mode="after")
    def one_action(self) -> Self:
        """Exactly one action, as the command line's exclusive group requires."""
        given = [a for a in ACTIONS if getattr(self, a)]
        if len(given) != 1:
            raise ValueError("a concept request names exactly one action")
        return self


def concept_command(
    store: GraphStore, instance: str, request: ConceptRequest, delivery: Delivery
) -> dict[str, Any]:
    """Run the concept command for the bearer's instance; a decision is applied at most once."""
    args = argparse.Namespace(instance=instance, **request.model_dump())
    if not any(getattr(request, d) for d in DECISIONS):
        return run_concept(args, store)
    if delivery.request_id is None:
        raise SetupError("a concept decision needs a request id")
    receipt = receipt_for(instance, delivery.request_id, CONCEPT, request.model_dump(mode="json"))
    if delivery.resolve:
        return resolve(store, receipt)
    return run_concept(args, store, receipt)


class UnmergeCommand(StrictModel):
    """``anamnema unmerge``'s arguments."""

    note: Nonempty
    reason: Nonempty


def unmerge_command(
    store: GraphStore, instance: str, request: UnmergeCommand, delivery: Delivery
) -> dict[str, Any]:
    """Undo one merge for the bearer's instance, at most once per request id."""
    if delivery.request_id is None:
        raise SetupError("an unmerge needs a request id")
    receipt = receipt_for(instance, delivery.request_id, UNMERGE, request.model_dump(mode="json"))
    if delivery.resolve:
        return resolve(store, receipt)
    return MergeGraph(store).unmerge(instance, request.note, request.reason, receipt)


class RewordCommand(StrictModel):
    """``anamnema reword``'s arguments; ``by`` defaults to the bearer's instance."""

    note: Nonempty
    text: Nonempty
    reason: Nonempty
    by: Nonempty | None = None


def reword_command(
    engine: MemoryEngine, instance: str, request: RewordCommand, delivery: Delivery
) -> dict[str, Any]:
    """Reword one of the bearer's notes, at most once per request id."""
    if delivery.request_id is None:
        raise SetupError("a reword needs a request id")
    receipt = receipt_for(instance, delivery.request_id, REWORD, request.model_dump(mode="json"))
    if delivery.resolve:
        return resolve(engine.store, receipt)
    asked = RewordRequest(
        note=request.note, text=request.text, reason=request.reason, by=request.by or instance
    )
    return engine.reword(instance, asked, receipt)


def check_command(
    engine: MemoryEngine, instance: str, request: Correction, delivery: Delivery
) -> dict[str, Any]:
    """One check with the models this service was started with.

    A check carries its own id and the engine applies one id once, so the same check sent again
    answers ``applied: false``; its outcome is read with ``history``, never by a lookup here.
    """
    if delivery.resolve:
        raise SetupError(
            f"a check is looked up with `anamnema history --note {request.note}`, by its id "
            f"{request.id}"
        )
    return engine.check(instance, request)
