"""Apply a typed write at most once: its effect and its receipt commit in one transaction.

A write sent with a request id is bound to the authenticated instance, the operation and the
normalized payload. Inside the transaction that makes the effect, the receipt is looked up
first: a stored one answers with its stored result and nothing is applied again; one stored
for a different operation or payload refuses the request. Otherwise the effect is made and the
receipt created in the same transaction, under a unique constraint, so a crash leaves both or
neither, and of two concurrent requests with one id only one commits.

A lookup (``resolve``) only reads: an unknown id fails closed and applies nothing, whether the
write never arrived or its record is gone.

This covers effects inside the graph transaction only. A write whose effect reaches the
archive, a file or another service needs its own reconciliation before it may carry a receipt.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from neo4j import ManagedTransaction
from neo4j.exceptions import ConstraintError

from anamnema.graph_store import GraphStore, MemoryConflict, StoreUnavailable, query
from anamnema.setup_config import SetupError

MAX_REQUEST_ID = 64


class ReceiptUnknown(SetupError):
    """No receipt for this request id: nothing is applied by a lookup."""


@dataclass(frozen=True)
class Receipt:
    """One write's identity: who sent it, what it does and exactly what it carried."""

    instance: str
    request_id: str
    operation: str
    digest: str

    @property
    def key(self) -> str:
        """The receipt's graph id; the instance is part of it, so ids never cross instances."""
        return hashlib.sha256(f"{self.instance}\n{self.request_id}".encode()).hexdigest()


def receipt_for(instance: str, request_id: str, operation: str, payload: dict[str, Any]) -> Receipt:
    """The receipt identity of one request; the payload is normalized before it is hashed."""
    if not request_id or len(request_id) > MAX_REQUEST_ID or not request_id.isalnum():
        raise SetupError("a request id is 1 to 64 letters or digits")
    normal = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(f"{operation}\n{normal}".encode()).hexdigest()
    return Receipt(instance, request_id, operation, digest)


def stored(tx: ManagedTransaction, label: str, receipt: Receipt) -> dict[str, Any] | None:
    """The stored result for this receipt, or None; a reused id with other content conflicts."""
    rows = query(
        tx,
        f"MATCH (r:{label} {{id:$id}}) RETURN r.digest AS digest, r.result AS result",
        id=receipt.key,
    )
    if not rows:
        return None
    if rows[0]["digest"] != receipt.digest:
        raise MemoryConflict("this request id was used for a different operation or payload")
    result: dict[str, Any] = json.loads(rows[0]["result"])
    return result


def record(tx: ManagedTransaction, label: str, receipt: Receipt, result: dict[str, Any]) -> None:
    """Create the receipt in the effect's own transaction; a second one breaks the constraint."""
    kept = json.dumps(result, sort_keys=True, ensure_ascii=False)
    query(
        tx,
        f"CREATE (r:{label} {{id:$id, instance:$instance, operation:$operation, "
        "digest:$digest, result:$result, at:datetime()})",
        id=receipt.key,
        instance=receipt.instance,
        operation=receipt.operation,
        digest=receipt.digest,
        result=kept,
    )


def apply_once(
    store: GraphStore,
    receipt: Receipt,
    effect: Callable[[ManagedTransaction], dict[str, Any]],
) -> dict[str, Any]:
    """Run ``effect`` and its receipt in one transaction, or answer with the stored result.

    A concurrent request with the same id that commits first makes this one fail on the
    constraint with nothing applied; its stored result is then the answer.
    """
    label = store.settings.receipt_label

    def work(tx: ManagedTransaction) -> dict[str, Any]:
        found = stored(tx, label, receipt)
        if found is not None:
            return {**found, "replayed": True}
        result = effect(tx)
        record(tx, label, receipt, result)
        return result

    try:
        return store.write(work)
    except StoreUnavailable as exc:
        if not isinstance(exc.__cause__, ConstraintError):
            raise
    return {**resolve(store, receipt), "replayed": True}


def resolve(store: GraphStore, receipt: Receipt) -> dict[str, Any]:
    """The stored result of a request id, read only; an unknown id applies nothing."""
    label = store.settings.receipt_label
    found = store.write(lambda tx: stored(tx, label, receipt))
    if found is None:
        raise ReceiptUnknown(
            "no record of this request id for this operation: a lookup applies nothing. "
            "Read the current state, then send a new request if the change is still wanted"
        )
    return found


# A write whose effect reaches beyond the graph is staged: reserved as accepted, with what it
# needs to finish, before any effect; stored once its graph effect and result commit together.
ACCEPTED = "accepted"
STORED = "stored"


class RequestInProgress(MemoryConflict):
    """The request id is accepted and not stored: a second submission does not run it."""


def _staged(row: dict[str, Any], receipt: Receipt) -> dict[str, Any]:
    if row["digest"] != receipt.digest:
        raise MemoryConflict("this request id was used for a different operation or payload")
    return {
        "state": row["state"] or STORED,
        "held": json.loads(row["held"]) if row["held"] else None,
        "result": json.loads(row["result"]) if row["result"] else None,
    }


STAGED = (
    "MATCH (r:{label} {{id:$id}}) "
    "RETURN r.digest AS digest, r.state AS state, r.held AS held, r.result AS result"
)


def staged(tx: ManagedTransaction, label: str, receipt: Receipt) -> dict[str, Any] | None:
    """The receipt's state, what it holds and its result, or None; another payload conflicts."""
    rows = query(tx, STAGED.format(label=label), id=receipt.key)
    return _staged(rows[0], receipt) if rows else None


def reserve(store: GraphStore, receipt: Receipt, held: dict[str, Any]) -> dict[str, Any] | None:
    """Create the receipt as accepted, holding what the write needs to finish; None when this
    call reserved it, else the state already kept for the id (a concurrent twin's included)."""
    label = store.settings.receipt_label

    def work(tx: ManagedTransaction) -> dict[str, Any] | None:
        found = staged(tx, label, receipt)
        if found is not None:
            return found
        query(
            tx,
            f"CREATE (r:{label} {{id:$id, instance:$instance, operation:$operation, "
            "digest:$digest, state:$state, held:$held, at:datetime()})",
            id=receipt.key,
            instance=receipt.instance,
            operation=receipt.operation,
            digest=receipt.digest,
            state=ACCEPTED,
            held=json.dumps(held, sort_keys=True, ensure_ascii=False),
        )
        return None

    try:
        return store.write(work)
    except StoreUnavailable:
        # A twin's receipt created first fails this create; the driver reports that conflict
        # in more than one shape, so the receipt itself is read rather than the error.
        found = store.write(lambda tx: staged(tx, label, receipt))
        if found is None:
            raise
        return found


def locked(tx: ManagedTransaction, label: str, receipt: Receipt) -> dict[str, Any]:
    """Take the receipt's write lock, then read its state: two finishers run one at a time, and
    the second reads what the first committed."""
    query(tx, f"MATCH (r:{label} {{id:$id}}) SET r.locked_at=datetime()", id=receipt.key)
    found = staged(tx, label, receipt)
    if found is None:
        raise ReceiptUnknown("the request's reservation is gone; nothing was applied")
    return found


def settle(tx: ManagedTransaction, label: str, receipt: Receipt, result: dict[str, Any]) -> None:
    """Mark the receipt stored with its result, in the transaction that made the effect; a
    reservation gone meanwhile rolls the effect back with it."""
    rows = query(
        tx,
        f"MATCH (r:{label} {{id:$id}}) SET r.state=$state, r.result=$result RETURN r.id AS id",
        id=receipt.key,
        state=STORED,
        result=json.dumps(result, sort_keys=True, ensure_ascii=False),
    )
    if not rows:
        raise ReceiptUnknown("the request's reservation is gone; nothing was applied")


def look_up(store: GraphStore, receipt: Receipt) -> dict[str, Any]:
    """The kept state of a request id, read only; an unknown id applies nothing."""
    rows = store.read(STAGED.format(label=store.settings.receipt_label), id=receipt.key)
    if not rows:
        raise ReceiptUnknown(
            "no record of this request id for this operation: a lookup applies nothing. "
            "Read the current state, then send a new request if the change is still wanted"
        )
    return _staged(rows[0], receipt)


def kept(
    store: GraphStore, instance: str, request_id: str, operation: str
) -> dict[str, Any] | None:
    """The stored result of one request id of ``instance`` for ``operation``; None when the id
    has no receipt. Read only, inside the store's transaction when it is bound to one.

    Raises:
        MemoryConflict: When the id holds another operation's receipt, or one not yet stored.
    """
    key = Receipt(instance, request_id, operation, "").key
    rows = store.read(
        f"MATCH (r:{store.settings.receipt_label} {{id:$id}}) "
        "RETURN r.operation AS operation, r.state AS state, r.result AS result",
        id=key,
    )
    if not rows:
        return None
    if rows[0]["operation"] != operation:
        raise MemoryConflict(f"request id {request_id} holds another operation's receipt")
    if (rows[0]["state"] or STORED) != STORED:
        raise MemoryConflict(f"request id {request_id} is accepted and not yet stored")
    found: dict[str, Any] = json.loads(rows[0]["result"])
    return found
