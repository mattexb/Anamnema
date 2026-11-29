"""Was a delivered note used? Judged at the turn end from the answer, and a note never used fades.

Ported from the source project (7b8d1c9, alignment feature 13, 2026-11-28): ``usefulness.py`` and the
``count_usefulness``/``count_judged`` writes of ``graph.py`` (noise fix part 2, with
fading). At Stop each note the prompt delivered with this message is
scored against the final answer: the answer cut into encoder-sized pieces, each embedded as a
query, a note's best piece counts, the search's own score. At least ``use_floor`` is one more
``useful``, below ``unused_floor`` one more ``not_useful`` (off at -1, the lowest cosine: one miss
tells nothing), between them nothing. Each judged delivery counts one ``use_judged``; a note
judged at least ``fade_after`` times and never once useful stops coming on a message by itself,
unless its kind or an entity it is about is exempt. A search asked for, a briefing and the road
before an action still bring it; one ``useful`` brings it back. Nothing is deleted or rewritten.
"""

from collections.abc import Iterable
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Any

from neo4j import ManagedTransaction
from pydantic import Field, ValidationError

from anamnema.archive_models import digest
from anamnema.graph_search import GraphSearch
from anamnema.graph_store import GraphStore, query
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import Nonempty, SetupError, StrictModel


class UsefulnessPolicy(StrictModel):
    """the source project's ``use_floor``, ``unused_floor``, ``fade_after`` and fading exemptions; a floor
    of null turns the judgement off, and with it fading."""

    use_floor: Annotated[float, Field(ge=-1, le=1)] | None
    unused_floor: Annotated[float, Field(ge=-1, le=1)] | None
    fade_after: Annotated[int, Field(gt=0)] | None
    fade_exempt_kinds: tuple[Nonempty, ...]
    fade_exempt_entity_types: tuple[Nonempty, ...]


def usefulness_policy(path: Path | None = None) -> UsefulnessPolicy:
    try:
        raw = (
            path.read_text(encoding="utf-8")
            if path
            else files("anamnema").joinpath("config/usefulness.json").read_text(encoding="utf-8")
        )
        return UsefulnessPolicy.model_validate_json(raw)
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError(f"invalid usefulness policy ({type(exc).__name__})") from exc


def faded(note: dict[str, Any], entity_types: Iterable[str], policy: UsefulnessPolicy) -> bool:
    """Whether the note has faded: judged at least ``fade_after`` times, never once used; a
    note of an exempt kind, or about an entity of an exempt type, never fades (a
    rule works by shaping what is done, which no answer repeats)."""
    if policy.fade_after is None or policy.use_floor is None or policy.unused_floor is None:
        return False
    if str(note.get("kind") or "") in policy.fade_exempt_kinds:
        return False
    if set(entity_types) & set(policy.fade_exempt_entity_types):
        return False
    judged = int(note.get("use_judged") or 0)
    return judged >= policy.fade_after and int(note.get("useful") or 0) == 0


def entity_types(store: GraphStore, instance: str, notes: list[str]) -> dict[str, set[str]]:
    """The types of the live entities each note is about."""
    if not notes:
        return {}
    s = store.settings
    rows = store.read(
        f"MATCH (n:{s.note_label} {{instance:$instance}})-[:ABOUT_ENTITY]->"
        f"(e:{s.entity_label} {{instance:$instance}}) "
        "WHERE n.note_id IN $notes AND e.status <> 'dropped' "
        "RETURN n.note_id AS note, collect(DISTINCT e.type) AS types",
        instance=instance,
        notes=notes,
    )
    return {str(r["note"]): {str(t) for t in r["types"]} for r in rows}


def judge(scores: dict[str, float], policy: UsefulnessPolicy) -> tuple[list[str], list[str]]:
    """The notes judged used and not used; a score between the floors is not judged."""
    if policy.use_floor is None or policy.unused_floor is None:
        return [], []
    used = sorted(n for n, s in scores.items() if s >= policy.use_floor)
    unused = sorted(n for n, s in scores.items() if s < policy.unused_floor)
    return used, unused


def answer_scores(
    store: GraphStore, encoder: CPUEncoder, instance: str, notes: list[str], answer: str
) -> dict[str, float]:
    """Each note's best score against the answer's pieces of the encoder's input size."""
    size = encoder.policy.input_characters
    pieces = [answer[start : start + size] for start in range(0, len(answer), size)]
    best: dict[str, float] = {}
    search = GraphSearch(store)
    for vector in encoder.encode(pieces, passage=False) if pieces else ():
        for note, score in search.similarities(instance, tuple(vector), notes).items():
            best[note] = max(score, best.get(note, score))
    return best


def count(
    store: GraphStore, instance: str, marks: tuple[list[str], list[str]], judged: list[str]
) -> None:
    """One more ``useful`` or ``not_useful`` for the marked notes, and one more ``use_judged``
    for each judged one; this assistant's own notes only, in one transaction."""
    used, unused = marks
    rows = [{"id": digest([instance, i]), "used": 1, "unused": 0} for i in used]
    rows += [{"id": digest([instance, i]), "used": 0, "unused": 1} for i in unused]
    label = store.settings.note_label

    def work(tx: ManagedTransaction) -> None:
        if rows:
            query(
                tx,
                f"UNWIND $rows AS row MATCH (n:{label} {{id:row.id, instance:$instance}}) "
                "SET n.useful = coalesce(n.useful, 0) + row.used, "
                "n.not_useful = coalesce(n.not_useful, 0) + row.unused, "
                "n.use_judged_at = datetime()",
                rows=rows,
                instance=instance,
            )
        if judged:
            query(
                tx,
                f"MATCH (n:{label} {{instance:$instance}}) WHERE n.id IN $ids "
                "SET n.use_judged = coalesce(n.use_judged, 0) + 1",
                ids=[digest([instance, i]) for i in judged],
                instance=instance,
            )

    store.write(work)


def record_use(
    store: GraphStore,
    encoder: CPUEncoder,
    instance: str,
    turn: tuple[str, list[str], bool],
    policy: UsefulnessPolicy,
) -> dict[str, Any]:
    """Judge and count the use of one message's prompt notes against its answer. ``first`` is
    False when this message was judged once already: a turn a Stop hook holds open stops again
    with a new answer, which may use a note, but the notes came only once, so the delivery that
    fading counts is not counted again (the source project, 2026-11-11)."""
    answer, notes, first = turn
    if policy.use_floor is None or policy.unused_floor is None or not answer.strip() or not notes:
        return {"used": [], "unused": [], "judged": 0}
    scores = answer_scores(store, encoder, instance, notes, answer)
    used, unused = judge(scores, policy)
    count(store, instance, (used, unused), sorted(scores) if first else [])
    return {"used": used, "unused": unused, "judged": len(scores) if first else 0}
