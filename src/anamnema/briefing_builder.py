"""Owned evidence to structured recall and an immutable, independently verified bundle."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any, cast

from pydantic import JsonValue, TypeAdapter

from anamnema.archive_models import canonical, digest
from anamnema.briefing_change import changed_since, rebuild_policy
from anamnema.briefing_condense import CUT_FOR_SIZE, condense
from anamnema.briefing_files import BriefFiles
from anamnema.briefing_inputs import BriefBatch, BriefInputs, prepare_briefing
from anamnema.briefing_models import (
    LOST_IN_COMBINING,
    UNACCOUNTED,
    BriefAnswer,
    BriefLedger,
    CombinedBrief,
)
from anamnema.briefing_policy import BriefingPolicy
from anamnema.briefing_render import RenderedBrief, render_briefing
from anamnema.briefing_select import BriefSelector, brief_selector, select_briefing
from anamnema.graph_store import GraphStore
from anamnema.memory_sources import SourceLookup
from anamnema.native_judge import Judge, Judgement
from anamnema.setup_config import SetupError
from anamnema.speech import scrub
from anamnema.speech_policy import SpeechPolicy

JSON_VALUE = TypeAdapter(JsonValue)
JSON_OBJECT = TypeAdapter(dict[str, JsonValue])


class BriefBuilder:
    """A failed read never becomes processed; selection alone is never successful recall."""

    def __init__(
        self,
        graph: GraphStore,
        sources: SourceLookup,
        judge: Judge,
        policy: BriefingPolicy,
        speech: SpeechPolicy,
        files: BriefFiles | None,
    ) -> None:
        self.graph, self.sources, self.judge = graph, sources, judge
        self.policy, self.speech, self.files = policy, speech, files

    def rebuild(self, instance: str, identity: str) -> dict[str, Any]:
        """Refresh the same declared focus; unchanged ready snapshots need no model call."""
        files = self._files()
        previous, _ = files.read(instance, identity)
        behind = self.still_current(instance, dict(previous.metadata))
        if behind is not None:
            return kept(files, instance, identity, behind)
        subject, selectors, parent, origins = rebuild_request(dict(previous.metadata))
        return {
            **self.build(instance, subject, selectors, parent, origins),
            "unchanged": False,
            "rebuilt_from": identity,
        }

    def still_current(self, instance: str, metadata: dict[str, Any]) -> str | None:
        """None when a briefing with this record must be rebuilt; otherwise how far it is
        behind ("" when its notes are the same). A change under the threshold keeps the briefing
        and says it is behind, with the count; a different reader, or a record that cannot show
        what it was built from, always rebuilds."""
        _, selectors, _, _ = rebuild_request(metadata)
        selected = select_briefing(self.graph, instance, selectors, self.graph.settings.max_items)
        same_reader = (
            metadata.get("status") == "ready"
            and metadata.get("policy") == digest(self.policy.model_dump(mode="json"))
            and metadata.get("speech") == digest(self.speech.model_dump(mode="json"))
            and metadata.get("judge") == self.judge.identity
            and metadata.get("unresolved") == list(selected.unresolved)
        )
        same_notes = metadata.get("input") == digest(JSON_VALUE.validate_python(selected.notes))
        change = changed_since(metadata, selected.notes)
        if same_reader and (same_notes or not change.due(rebuild_policy())):
            return "" if same_notes else change.reason
        return None

    def build(
        self,
        instance: str,
        subject: str,
        selectors: tuple[BriefSelector, ...],
        parent: str = "",
        origins: tuple[dict[str, Any], ...] = (),
    ) -> dict[str, Any]:
        """Generate only from owned source-verified notes; persist partial accounting visibly."""
        rendered, metadata = self.compose(instance, subject, selectors, parent, origins)
        return saved(self._files(), instance, rendered, metadata)

    def compose(
        self,
        instance: str,
        subject: str,
        selectors: tuple[BriefSelector, ...],
        parent: str = "",
        origins: tuple[dict[str, Any], ...] = (),
    ) -> tuple[RenderedBrief, dict[str, Any]]:
        """The briefing's pages and its record, judged from owned source-verified notes; no file
        is written, so the pages can be composed where the judge runs and saved elsewhere."""
        # When the build started: a note added, checked or rewritten after it is a change.
        started = datetime.now(UTC).isoformat()
        subject = " ".join(scrub(subject, self.speech)[0].split())
        if not subject:
            raise SetupError("briefing subject is empty")
        selected = select_briefing(self.graph, instance, selectors, self.graph.settings.max_items)
        if not selected.notes:
            raise SetupError("briefing selectors resolved no owned notes; nothing generated")
        ledger = BriefLedger(
            tuple(str(note["id"]) for note in selected.notes),
            passed_over_share=self.policy.passed_over_share,
        )
        ledger.problems.extend("unresolved selector: " + key for key in selected.unresolved)
        sources, eligible = self._read_sources(instance, selected.notes, ledger)
        inputs = prepare_briefing(eligible, sources, self.policy, self.speech)
        # Past the read limit the first notes are read and the rest left as a tail: the first
        # page is still served, never nothing.
        ledger.beyond = set(inputs.unread)
        warnings = self._warnings(inputs, len(selected.notes))
        models = self._read_batches(subject, inputs, ledger)
        if len(inputs.batches) > 1 and ledger.claims:
            self._combine(subject, ledger, models)
        rendered = render_briefing(subject, ledger, self.policy, warnings=warnings)
        condensed = False
        if ledger.claims and rendered.tokens_estimated[0] > self.policy.ceiling:
            header = rendered.pages[0].split("\n## ", 1)[0]
            result = condense(subject, ledger, self.policy, self.judge, header)
            if result is not None:
                ledger.claims = result.front
                models.update(result.models)
                rendered = render_briefing(
                    subject,
                    ledger,
                    self.policy,
                    carried_overflow=result.overflow,
                    warnings=warnings,
                )
                condensed = True
        metadata: dict[str, Any] = {
            "subject": subject,
            "status": ledger.status,
            "selected": list(ledger.selected),
            "read": sorted(ledger.processed),
            "unread": sorted(set(ledger.selected) - ledger.processed),
            "selectors": [selector.key for selector in selectors],
            "unresolved": list(selected.unresolved),
            "problems": list(ledger.problems),
            "models": sorted(models),
            "judge": self.judge.identity,
            "policy": digest(self.policy.model_dump(mode="json")),
            "speech": digest(self.speech.model_dump(mode="json")),
            "input": digest(JSON_VALUE.validate_python(selected.notes)),
            "broad": inputs.broad,
            "tokens_estimated": list(rendered.tokens_estimated),
            "oversized_pages": list(rendered.oversized_pages),
            "condensed": condensed,
            # What a later request on the same subject checks against: the
            # notes page 1 cites, the notes judged off the subject, each further page's notes,
            # and the briefing this one narrows.
            "cited": list(rendered.cited_pages[0]) if rendered.cited_pages else [],
            "judged": judged(ledger, rendered.cited_pages),
            "pages": [list(cited) for cited in rendered.cited_pages[1:]],
            "parent": parent,
            # The subjects first asked behind a compaction rebuild, each with its first
            # selectors; empty for a briefing built from its own ask.
            "origins": list(origins),
            # The notes past the read limit, for a later build under this one.
            "tail": sorted(ledger.beyond),
            "started": started,
        }
        return rendered, metadata

    def _files(self) -> BriefFiles:
        if self.files is None:
            raise SetupError("this briefing builder composes only; it has no briefing files")
        return self.files

    def _read_sources(
        self, instance: str, notes: list[dict[str, Any]], ledger: BriefLedger
    ) -> tuple[dict[str, list[str]], list[dict[str, Any]]]:
        sources: dict[str, list[str]] = {}
        eligible: list[dict[str, Any]] = []
        for note in notes:
            identity = str(note["id"])
            try:
                sources[identity] = self._rows(instance, note)
            except SetupError as exc:
                ledger.problems.append("source unavailable: " + identity + ": " + str(exc))
                continue
            eligible.append(note)
        return sources, eligible

    def _warnings(self, inputs: BriefInputs, found: int) -> list[str]:
        warnings: list[str] = []
        if inputs.broad:
            warnings.append(self.policy.broad_warning)
        if inputs.unread:
            read = found - len(inputs.unread)
            warnings.append(self.policy.partial_warning.format(read=read, found=found))
        return warnings

    def _read_batches(self, subject: str, inputs: BriefInputs, ledger: BriefLedger) -> set[str]:
        """Every batch read by the judge, at most ``parallel_reads`` at once; the answers are
        applied to the ledger in batch order, so the result never depends on which came first."""

        def read(batch: BriefBatch) -> Judgement[BriefAnswer] | SetupError:
            prompt = self.policy.instructions + "\n\nSubject: " + subject + "\n\n" + batch.text
            try:
                return self.judge.judge(prompt, BriefAnswer)
            except SetupError as exc:
                return exc

        batches = list(inputs.batches)
        workers = max(1, min(self.policy.parallel_reads, len(batches)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(read, batches))
        models: set[str] = set()
        for batch, result in zip(batches, results, strict=True):
            if isinstance(result, SetupError):
                ledger.problems.append("read batch failed: " + str(result))
                continue
            ledger.read(result.answer, batch.labels)
            models.update(result.models)
        return models

    def _rows(self, instance: str, note: dict[str, Any]) -> list[str]:
        opened = self.sources.open_note(self.graph, instance, str(note["id"]))
        context, rows = opened.get("context"), opened.get("rows")
        if not isinstance(context, dict) or context.get("status") == "unavailable":
            raise SetupError("briefing requires verified attributed source context")
        if not isinstance(rows, list) or not rows:
            raise SetupError("briefing source context has no dialogue rows")
        valid = [row for row in rows if isinstance(row, dict)]
        cited = {index for index, row in enumerate(valid) if row.get("cited") is True}
        if not cited:
            raise SetupError("briefing source context has no attributed cited rows")
        chosen = sorted(
            sorted(range(len(valid)), key=lambda i: (i not in cited, i))[: self.policy.source_rows]
        )
        return [
            f"{valid[index].get('speaker', '')}: {valid[index].get('text', '')}" for index in chosen
        ]

    def _combine(self, subject: str, ledger: BriefLedger, models: set[str]) -> None:
        labels = {f"n{index}": identity for index, identity in enumerate(ledger.selected, 1)}
        reverse = {identity: label for label, identity in labels.items()}
        claims = [
            {
                **claim.model_dump(mode="json"),
                "notes": [reverse[identity] for identity in claim.notes],
            }
            for claim in ledger.claims
        ]
        prompt = (
            self.policy.combine_instructions
            + "\n\nSubject: "
            + subject
            + "\n\n"
            + canonical(JSON_VALUE.validate_python({"claims": claims})).decode("utf-8")
        )
        try:
            result = self.judge.judge(prompt, CombinedBrief)
        except SetupError as exc:
            ledger.problems.append("combine failed; partial claims retained: " + str(exc))
            return
        ledger.combine(result.answer, labels)
        models.update(result.models)


def judged(ledger: BriefLedger, cited_pages: tuple[tuple[str, ...], ...]) -> list[str]:
    """The notes the judge itself left out as off the subject: never one it skipped, one lost in
     combining, one cut for size (its claim is on a further page), one cited or never read
    ."""
    written = {UNACCOUNTED, LOST_IN_COMBINING, CUT_FOR_SIZE}
    cited = {note for page in cited_pages for note in page}
    explicit = {item.note for item in ledger.left_out if item.reason not in written}
    return sorted((explicit & ledger.processed) - cited)


def rebuild_request(
    metadata: dict[str, Any],
) -> tuple[str, tuple[BriefSelector, ...], str, tuple[dict[str, Any], ...]]:
    """What a briefing's record says to rebuild it from: its subject, selectors, the briefing it
    narrows and the subjects first asked behind it."""
    subject, keys = metadata.get("subject"), metadata.get("selectors")
    if not isinstance(subject, str) or not subject.strip() or not isinstance(keys, list):
        raise SetupError("briefing has no valid rebuild subject or selector provenance")
    names = cast(list[Any], keys)
    if not names or any(not isinstance(key, str) for key in names):
        raise SetupError("briefing rebuild selectors are invalid")
    selectors = tuple(brief_selector(str(key)) for key in names)
    found = metadata.get("origins")
    listed = cast(list[Any], found) if isinstance(found, list) else []
    origins = tuple(cast(dict[str, Any], o) for o in listed if isinstance(o, dict))
    return subject, selectors, str(metadata.get("parent") or ""), origins


def saved(
    files: BriefFiles, instance: str, rendered: RenderedBrief, metadata: dict[str, Any]
) -> dict[str, Any]:
    """Save a composed briefing and answer with what was stored."""
    identity = files.save(instance, rendered, JSON_OBJECT.validate_python(metadata))
    manifest, pages = files.read(instance, identity)
    return {
        "briefing": identity,
        "status": metadata["status"],
        "pages": [str(p) for p in pages],
        "metadata": manifest.metadata,
        "condensed": metadata["condensed"],
    }


def kept(files: BriefFiles, instance: str, identity: str, behind: str) -> dict[str, Any]:
    """A briefing kept by a rebuild, with how far behind it is."""
    previous, pages = files.read(instance, identity)
    return {
        "briefing": identity,
        "status": "ready",
        "pages": [str(page) for page in pages],
        "metadata": previous.metadata,
        "unchanged": True,
        "behind": behind,
        "rebuilt_from": identity,
    }
