"""Source-verified naming batches with explicit writes and correction-safe persistence."""

import json
from typing import Any

from anamnema.graph_store import GraphStore
from anamnema.memory_sources import SourceLookup
from anamnema.naming_graph import NamingGraph, SubjectWrite
from anamnema.naming_writer import NamingWriter
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import SetupError


class NamingBuilder:
    """Model/encoder errors leave notes pending; only a current judged snapshot can land."""

    def __init__(
        self, store: GraphStore, writer: NamingWriter, encoder: CPUEncoder, sources: SourceLookup
    ) -> None:
        self.graph, self.writer, self.encoder, self.sources = (
            NamingGraph(store),
            writer,
            encoder,
            sources,
        )
        if writer.policy.batch > store.settings.max_items:
            raise SetupError("naming batch exceeds configured graph bounds")
        if encoder.policy.dimensions != store.settings.dimensions:
            raise SetupError("naming encoder and graph dimensions differ")

    def build(self, instance: str, identities: tuple[str, ...]) -> dict[str, Any]:
        """Judge, embed and write the subjects of these notes; the command's dry run calls no
        model, so there is no preview that judges."""
        if not instance:
            raise SetupError("naming requires an owner")
        if len(identities) > self.graph.store.settings.max_items or len(set(identities)) != len(
            identities
        ):
            raise SetupError("naming selection exceeds graph bounds or repeats an identity")
        notes = [self.graph.store.note(instance, identity) for identity in identities]
        calls: list[dict[str, Any]] = []
        for start in range(0, len(notes), self.writer.policy.batch):
            batch = notes[start : start + self.writer.policy.batch]
            # Marked first: a batch whose model call fails rotates behind untouched notes.
            self.graph.attempted(instance, batch)
            calls.append(self.write(instance, batch, self.draft(instance, batch)))
        return self.report(calls)

    @staticmethod
    def report(calls: list[dict[str, Any]]) -> dict[str, Any]:
        """The run's answer from each batch's own."""
        return {
            "mode": "apply",
            "status": "partial"
            if any(call["left_pending"] or call["stale_or_absent"] for call in calls)
            else "success",
            "calls": calls,
            "stored": sum(call["stored"] for call in calls),
        }

    def _rows(self, instance: str, note: dict[str, Any]) -> list[str]:
        opened = self.sources.open_note(self.graph.store, instance, str(note["id"]))
        context, rows = opened.get("context"), opened.get("rows")
        if (
            not isinstance(context, dict)
            or context.get("status") == "unavailable"
            or not isinstance(rows, list)
            or not rows
        ):
            raise SetupError("naming requires verified attributed source context")
        selected = [row for row in rows if isinstance(row, dict) and row.get("cited") is True]
        if not selected:
            raise SetupError("naming context has no cited source rows")
        return [
            f"{row.get('speaker', '')}: {row.get('text', '')}"
            for row in selected[: self.writer.policy.source_rows]
        ]

    def draft(self, instance: str, notes: list[dict[str, Any]]) -> dict[str, Any]:
        """The model's subjects for one batch, embedded, as JSON ready to write; nothing is
        written. Each proposal binds the text and sources it was judged on, so the write skips
        a note that changed since."""
        sources: dict[str, list[str]] = {}
        eligible: list[dict[str, Any]] = []
        problems: list[str] = []
        for note in notes:
            identity = str(note["id"])
            try:
                if len(str(note["text"])) > self.graph.store.settings.max_note_characters:
                    raise SetupError("naming text exceeds configured graph limit")
                sources[identity] = self._rows(instance, note)
            except SetupError as exc:
                problems.append(identity + ": " + str(exc))
                continue
            eligible.append(note)
        judgement = self.writer.judge(eligible, sources)
        by_id = {str(note["id"]): note for note in eligible}
        named = [item for item in judgement.subjects if item.known]
        vectors = (
            self.encoder.encode(
                [str(by_id[item.note]["text"]) for item in named],
                passage=True,
                subjects=[item.subject for item in named],
            )
            if named
            else ()
        )
        vector_of = {item.note: vector for item, vector in zip(named, vectors, strict=True)}
        proposals = [
            SubjectWrite(
                note=item.note,
                text=str(by_id[item.note]["text"]),
                source_ids=tuple(by_id[item.note]["source_ids"]),
                state="named" if item.known else "unknown",
                subject=item.subject,
                model=judgement.model,
                version=self.writer.policy.version,
                vector=vector_of.get(item.note),
            ).model_dump(mode="json")
            for item in judgement.subjects
        ]
        return {
            "proposals": proposals,
            "named": len(named),
            "model": judgement.model,
            "problems": problems + list(judgement.problems),
        }

    def write(
        self,
        instance: str,
        notes: list[dict[str, Any]],
        draft: dict[str, Any],
        graph: NamingGraph | None = None,
    ) -> dict[str, Any]:
        """Write a batch's drafted subjects; a note whose text or sources changed since the
        draft is skipped and counted. ``graph`` is this builder's graph bound to a transaction
        the caller holds."""
        proposals = tuple(
            SubjectWrite.model_validate_json(json.dumps(item)) for item in draft["proposals"]
        )
        stored = (graph or self.graph).write(instance, proposals)
        return {
            "notes": len(notes),
            "named": draft["named"],
            "unknown": len(proposals) - draft["named"],
            "left_pending": len(notes) - len(proposals),
            "stored": stored,
            "stale_or_absent": len(proposals) - stored,
            "model": draft["model"],
            "problems": draft["problems"],
        }
