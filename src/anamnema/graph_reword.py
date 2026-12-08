"""Reword a note: the same meaning in new words, the old words kept.

Ported from the source project (``graph_reword`` and ``correction_reword``, 2026-12-02). Matteo: the memory
speaks in one voice, so notes written in the first person are reworded into the assistant's
name. A reword is not a check: nothing was wrong, so no check is recorded and no trust moves.
The previous text goes to ``text_history`` with when, who and why; the note gets the new text's
vectors and pieces, and the cards resting on it are marked out of date. Its links, subject,
status, trust and checks stay as they are. One ownership-checked write transaction, applied only
while the note still reads the words it was reworded from.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from neo4j import ManagedTransaction

from anamnema.archive_models import digest
from anamnema.graph_store import GraphStore, query, vector_check
from anamnema.memory_models import RewordRequest, Rewrite
from anamnema.setup_config import SetupError
from anamnema.web_notes import WEB_KIND


def reword(
    store: GraphStore, instance: str, request: RewordRequest, before: str, rewritten: Rewrite
) -> bool:
    """Put the new words on the assistant's note if it still reads ``before``; False otherwise.

    Raises:
        SetupError: When the text is over the graph's bound or a vector does not fit.
    """
    if len(request.text) > store.settings.max_note_characters:
        raise SetupError("reworded text exceeds configured graph limit")
    for vector in (
        rewritten.query_vector,
        rewritten.passage_vector,
        *(p.vector for p in rewritten.pieces),
    ):
        vector_check(vector, store.settings)
    return store.write(lambda tx: _apply(tx, store, instance, (request, before), rewritten))


def _apply(
    tx: ManagedTransaction,
    store: GraphStore,
    instance: str,
    asked: tuple[RewordRequest, str],
    rewritten: Rewrite,
) -> bool:
    request, before = asked
    s = store.settings
    key = digest([instance, request.note])
    previous = json.dumps(
        {
            "text": before,
            "until": datetime.now(UTC).isoformat(),
            "by": request.by,
            "reason": request.reason,
        },
        ensure_ascii=False,
    )
    changed = query(
        tx,
        f"""
MATCH (n:{s.note_label} {{id:$key, instance:$instance}})
WHERE n.text=$before AND coalesce(n.kind,'')<>$web
SET n.text_history=coalesce(n.text_history,[])+[$previous],
    n.text=$text, n.query_vector=$query_vector, n.passage_vector=$passage_vector,
    n.embedded_with=$model, n.reworded_at=datetime(), n.reworded_by=$by
WITH n
OPTIONAL MATCH (old:{s.piece_label})-[:PART_OF]->(n)
DETACH DELETE old
WITH DISTINCT n
OPTIONAL MATCH (n)-[:ABOUT_ENTITY]->(e:{s.entity_label})
SET e.revision=e.revision+1, e.card_valid=false
RETURN DISTINCT n.id AS id
""",
        key=key,
        instance=instance,
        before=before,
        web=WEB_KIND,
        previous=previous,
        text=request.text,
        query_vector=list(rewritten.query_vector),
        passage_vector=list(rewritten.passage_vector),
        model=rewritten.embedded_with,
        by=request.by,
    )
    if not changed:
        return False
    store.write_pieces(tx, key, instance, rewritten.pieces)
    return True
