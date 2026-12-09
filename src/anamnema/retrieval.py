"""Source-derived fusion, relevance/trust floors, budget paging and accountable reranking."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Protocol

from anamnema.facets import facet_policy, facets_of
from anamnema.graph_search import GraphSearch, fuse, words_of
from anamnema.graph_store import GraphStore
from anamnema.memory_models import Facet, MemoryInputError
from anamnema.memory_rating import effective_trust, priority, rating_of
from anamnema.project_retire import RETIRED
from anamnema.retrieval_config import RetrievalSettings
from anamnema.search_log import SearchTrace, search_record, write_search
from anamnema.setup_config import SetupError
from anamnema.usefulness import entity_types, faded, usefulness_policy
from anamnema.web_notes import ACTIVE, web_header


class Ranker(Protocol):
    """Raw score per input document, never a semantic truth verdict."""

    def scores(self, question: str, documents: list[str]) -> list[float]:
        """Return validated finite scores in the documents' original order."""
        ...


class Retriever:
    """Common retrieval engine, independent of Claude or a future substrate extender."""

    def __init__(
        self, store: GraphStore, settings: RetrievalSettings, ranker: Ranker | None = None
    ) -> None:
        self.store = store
        self.settings = settings
        self.search = GraphSearch(store)
        self.ranker = ranker
        self.facets = facet_policy()
        # Which notes faded by use, so the prompt hook leaves them out.
        self.usefulness = usefulness_policy()
        if (
            max(
                settings.vector_candidates * settings.vector_oversample,
                settings.text_candidates,
                settings.pool + settings.meaning_pool,
            )
            > store.settings.max_items
        ):
            raise SetupError("retrieval candidate limits exceed graph request bounds")

    def recall(
        self,
        instance: str,
        question: str,
        vector: tuple[float, ...],
        facets: tuple[Facet, ...] = (),
        at: datetime | None = None,
        page: int = 1,
        floor: float | None = None,
    ) -> dict[str, Any]:
        """Deliver one source-linked page; outages are errors, not archive-absence claims.

        ``floor`` raises the similarity floor for this search, never lowers it: the hooks push
        only notes at least ``push_similarity`` close (0.85 against 0.78 by hand).
        """
        s = self.settings
        if not question.strip() or len(question) > s.max_question_characters or page < 1:
            raise MemoryInputError("question or page violates retrieval limits")
        if at is not None and at.tzinfo is None:
            raise MemoryInputError("historical search needs a timezone-aware instant")
        scored = self.search.meaning(instance, vector, s.vector_candidates * s.vector_oversample)
        scored = scored[: s.vector_candidates]
        similarity = dict(scored)
        meaning = list(similarity)
        words = self.search.words(instance, words_of(question, s.max_words), s.text_candidates)
        # The exact names the question itself holds join the asked ones.
        facets = tuple(
            {
                (f.kind, f.value): f for f in (*facets, *facets_of(question, None, self.facets))
            }.values()
        )
        named: set[str] = set(self.search.identifiers(instance, facets)) if facets else set()
        # A named note only lifts a note the meaning or word search found (the fusion below), so
        # only word matches need their exact similarity; a common name can name thousands.
        extras = s.subject_extras if floor is None else 0
        by_subject = (
            self.search.words(
                instance, words_of(question, s.max_words), s.text_candidates, "subject"
            )
            if extras
            else []
        )
        unscored = [
            identity
            for identity in dict.fromkeys([*words, *by_subject])
            if identity not in similarity
        ]
        similarity.update(self.search.similarities(instance, vector, unscored))
        fused = fuse([meaning, words, [i for i in meaning + words if i in named]], s.rank_fusion_k)
        fused = {
            identity: score
            for identity, score in fused.items()
            if similarity.get(identity, -1.0) >= max(s.min_similarity, floor or 0.0)
        }
        ranked = sorted(fused, key=lambda identity: (-fused[identity], identity))
        place = {identity: rank for rank, identity in enumerate(ranked)}
        closest = [identity for identity in meaning if identity in fused][: s.meaning_pool]
        for rank, identity in enumerate(closest):
            place[identity] = min(place[identity], rank)
        pool = sorted(
            set(ranked[: s.pool]) | set(closest), key=lambda identity: (place[identity], identity)
        )
        pages, readable, replaced = self._pages(instance, pool, place, similarity, at)
        trace = SearchTrace(
            instance,
            question,
            max(s.min_similarity, floor or 0.0),
            [[identity, round(similarity.get(identity, 0.0), 3)] for identity in pool],
            [str(header["id"]) for header in pages[0]] if pages else [],
        )
        rerank = self._rerank(question, pages, trace)
        if pages and extras:
            floor_value = max(s.min_similarity, floor or 0.0)
            relevant = [i for i in by_subject if similarity.get(i, -1.0) >= floor_value]
            pages = self._add_by_subject(instance, pages, relevant, similarity, extras, at)
        result: dict[str, Any] = {
            "page": page,
            "more": page < len(pages),
            "candidates": len(pool),
            "above_floor": readable,
            "notes": pages[page - 1] if page <= len(pages) else [],
            "rerank": rerank,
            "answer": None
            if readable
            else "no adequate index answer; the archive itself was not searched",
        }
        if replaced and page == 1:
            result["replaced"] = replaced[: s.page]
        if s.record_searches:
            record = search_record(trace, s.search_question_characters, result)
            write_search(s.searches_folder, record)
        return result

    def _pages(
        self,
        instance: str,
        pool: list[str],
        place: dict[str, int],
        similarity: dict[str, float],
        at: datetime | None,
    ) -> tuple[list[list[dict[str, Any]]], int, list[str]]:
        ordered, replaced = self._ordered_candidates(instance, pool, place, at)
        types = entity_types(self.store, instance, [str(item[2]["id"]) for item in ordered])
        pages: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        used = 0
        budget = self.settings.header_tokens * self.settings.characters_per_token
        for score, _, note in ordered:
            header = self._header(note, score, similarity[note["id"]], types)
            size = len(note["text"]) + self.settings.header_overhead_characters
            if current and (len(current) == self.settings.page or used + size > budget):
                pages.append(current)
                current, used = [], 0
            current.append(header)
            used += size
        if current:
            pages.append(current)
        return pages, len(ordered), replaced

    def _ordered_candidates(
        self, instance: str, pool: list[str], place: dict[str, int], at: datetime | None
    ) -> tuple[list[tuple[float, int, dict[str, Any]]], list[str]]:
        """The notes still worth bringing, one per text, by place, then priority.

         A question about now gets the current notes; one no longer active (outdated, replaced) is
         only named, in one line after them, and a question about a past date still reads it whole
        . The hooks search about now, so none of them pushes it.
        """
        now = datetime.now(UTC)
        kept: dict[str, tuple[float, int, dict[str, Any]]] = {}
        replaced: list[str] = []
        for identity in pool:
            note = self.store.note(instance, identity)
            if note.get("repeat_of"):
                # A repeat the cleanup pass marked is never brought again.
                continue
            said = datetime.fromisoformat(note["said_at"]) if note.get("said_at") else None
            if at is not None and said is not None and said > at:
                continue
            rating = rating_of(note)
            if (
                effective_trust(rating, self.store.settings.rating)
                < self.store.settings.rating.floor
            ):
                continue
            if at is None and str(note.get("status") or ACTIVE) != ACTIVE:
                replaced.append(replaced_line(note, self.settings.replaced_characters))
                continue
            text_key = " ".join(note["text"].split()).lower()
            kept.setdefault(
                text_key,
                (
                    priority(rating, at or now, at is None, self.store.settings.rating),
                    place[identity],
                    note,
                ),
            )
        ordered = sorted(kept.values(), key=lambda item: (item[1], -item[0], item[2]["id"]))
        return ordered, replaced

    def _add_by_subject(
        self,
        instance: str,
        pages: list[list[dict[str, Any]]],
        found: list[str],
        similarity: dict[str, float],
        extras: int,
        at: datetime | None,
    ) -> list[list[dict[str, Any]]]:
        """The first page kept as it is, plus up to ``extras`` notes found by subject words that it
        does not hold, in their order, past the same floors; a note moved up leaves its later page.

        Subject matches fused into the ranking cost right notes, so they only ever add.
        """
        first = pages[0]
        wanted = [identity for identity in found if identity not in {str(h["id"]) for h in first}]
        if not wanted:
            return pages
        place = {identity: rank for rank, identity in enumerate(wanted)}
        ordered, _ = self._ordered_candidates(instance, wanted, place, at)
        same_text = {" ".join(str(header["text"]).split()).lower() for header in first}
        types = entity_types(self.store, instance, [str(item[2]["id"]) for item in ordered])
        added: list[dict[str, Any]] = []
        for score, _, note in sorted(ordered, key=lambda item: item[1]):
            text = " ".join(str(note["text"]).split()).lower()
            if text in same_text:
                continue
            same_text.add(text)
            added.append(self._header(note, score, similarity[note["id"]], types))
            if len(added) == extras:
                break
        moved = {header["id"] for header in added}
        later = [[h for h in page if h["id"] not in moved] for page in pages[1:]]
        return [first + added, *[page for page in later if page]]

    def _header(
        self, note: dict[str, Any], score: float, similarity: float, types: dict[str, set[str]]
    ) -> dict[str, Any]:
        header = {
            key: note.get(key)
            for key in (
                "id",
                "text",
                "kind",
                "status",
                "superseded_by",
                "said_at",
                "event_time",
                "project",
                "source_ids",
            )
        }
        header.update(web_header(note))
        header.update(priority=score, similarity=similarity)
        if faded(note, types.get(str(note["id"]), set()), self.usefulness):
            header["faded"] = True  # the prompt hook leaves it out; a search still shows it
        return header

    def _rerank(
        self, question: str, pages: list[list[dict[str, Any]]], trace: SearchTrace
    ) -> dict[str, Any]:
        if not self.settings.rerank_enabled or not pages:
            return {"status": "disabled" if not self.settings.rerank_enabled else "empty"}
        if self.ranker is None:
            raise SetupError("reranking is enabled but no reranker was configured")
        head, rest = pages[0][: self.settings.rerank_page], pages[0][self.settings.rerank_page :]
        try:
            scores = self.ranker.scores(
                question[: self.settings.rerank_query_characters],
                [str(note["text"]) for note in head],
            )
        except SetupError as exc:
            return {"status": "failed", "reason": str(exc)}
        order = sorted(range(len(head)), key=lambda index: (-scores[index], index))
        ordered = [head[index] for index in order]
        trace.reranked = [[str(head[index]["id"]), round(scores[index], 4)] for index in order]
        kept = sum(
            scores[order[0]] - scores[index] <= self.settings.rerank_keep_within for index in order
        )
        pages[0] = ordered[:kept] + rest
        if kept < len(ordered):
            pages.insert(1, ordered[kept:])
        return {"status": "reranked", "kept": kept}


def replaced_line(note: dict[str, Any], characters: int) -> str:
    """One line naming a note no longer active: when it was replaced, by what, how it began.

    A decision retired with its project says so.
    """
    when = str(note.get("checked_at") or "undated")[:10]
    by = note.get("superseded_by")
    text = " ".join(str(note.get("text") or "").split())
    cut = text if len(text) <= characters else text[: characters - 1].rstrip() + "…"
    if note.get("status") == RETIRED:
        return f"retired with project {note.get('retired_project')}: {cut} [{note['id']}]"
    return f"replaced {when}{f' by {by}' if by else ''}: {cut} [{note['id']}]"
