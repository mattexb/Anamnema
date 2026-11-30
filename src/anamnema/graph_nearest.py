"""Source owner-budget widening, shared by vector and full-text candidate searches."""

from collections.abc import Callable
from typing import Any

WIDEN = 4
CYPHER_25 = "CYPHER 25"
# The caller's search runs as a subquery; only its own rows, at most $keep, and the count of every
# candidate leave the database.
OWNED_ROWS = """CYPHER 25
CALL () {{
{search}
}}
WITH id, score, mine ORDER BY score DESC
WITH count(*) AS seen, collect(CASE WHEN mine THEN {{id: id, score: score}} END) AS owned
RETURN seen, owned[..$keep] AS owned
"""


def owned_rows(statement: str) -> str:
    """Wrap an index search returning ``id``, ``score`` and ``mine`` so the owner filter runs in
    the database: one row back, ``seen`` (every candidate) and ``owned`` (at most ``$keep``)."""
    search = statement.strip().removeprefix(CYPHER_25).strip()
    return OWNED_ROWS.format(search=search)


def owned_nearest(fetch: Callable[[int], list[dict[str, Any]]], count: int) -> list[dict[str, Any]]:
    """Keep owned candidates, widening until the requested count or index exhaustion.

    Fixed global oversampling cannot guarantee an owner's candidate budget. The
    underlying index still supplies approximate nearest-neighbour results.

    ``fetch(limit)`` runs an ``owned_rows`` statement under that candidate budget. Each round
    brings back only the owner's rows: before, every candidate came back to Python, so an
    assistant with ten notes beside one with 43,000 widened to the whole index and received all
    of them each round (the source project, 2026-11-30: a word search of 3.5 s against a 5 s hook budget).
    """
    if count <= 0:
        return []
    limit = count
    while True:
        row = fetch(limit)[0]
        owned = [dict(item) for item in row["owned"]]
        if len(owned) >= count or int(row["seen"]) < limit:
            return owned[:count]
        limit *= WIDEN
