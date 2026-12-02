"""Pure bounded briefing evidence preparation; neither note data nor source rows are mutated."""

from dataclasses import dataclass
from typing import Any

from anamnema.archive_models import canonical
from anamnema.briefing_policy import BriefingPolicy
from anamnema.setup_config import SetupError
from anamnema.speech import scrub
from anamnema.speech_policy import SpeechPolicy


@dataclass(frozen=True)
class BriefBatch:
    """Short labels and their owned identities remain tied to the exact rendered evidence."""

    labels: dict[str, str]
    text: str


@dataclass(frozen=True)
class BriefInputs:
    """Every selected note remains accounted for even beyond the configured read budget."""

    batches: tuple[BriefBatch, ...]
    unread: tuple[str, ...]
    source_unavailable: tuple[str, ...]
    broad: bool


def _add_block(
    batches: list[BriefBatch], label: str, identity: str, block: str, policy: BriefingPolicy
) -> None:
    """The block joins the last batch if the batch byte limit allows, else opens a batch."""
    if batches and len((batches[-1].text + "\n\n" + block).encode("utf-8")) <= policy.batch_bytes:
        previous = batches.pop()
        batches.append(
            BriefBatch({**previous.labels, label: identity}, previous.text + "\n\n" + block)
        )
    else:
        batches.append(BriefBatch({label: identity}, block))


def prepare_briefing(
    notes: list[dict[str, Any]],
    sources: dict[str, list[str]],
    policy: BriefingPolicy,
    speech: SpeechPolicy,
) -> BriefInputs:
    """Pack whole sanitized note blocks; a read limit leaves an explicit never-read tail."""
    identities = [str(note["id"]) for note in notes]
    if len(identities) != len(set(identities)) or any(not i for i in identities):
        raise SetupError("briefing inputs contain repeated or empty note identities")
    batches: list[BriefBatch] = []
    unavailable: list[str] = []
    unread: list[str] = []
    size = 0
    exhausted = False
    for index, (identity, note) in enumerate(zip(identities, notes, strict=True), 1):
        label = f"n{index}"
        rows = sources.get(identity, [])
        if not rows:
            unavailable.append(identity)
        block = note_block(note, label, rows, policy, speech)
        weight = len(block.encode("utf-8"))
        if weight > policy.batch_bytes:
            raise SetupError("one briefing note exceeds the configured batch byte limit")
        separator = len(b"\n\n") if size else 0
        if exhausted or size + separator + weight > policy.read_bytes:
            unread.append(identity)
            exhausted = True
            continue
        size += separator + weight
        _add_block(batches, label, identity, block, policy)
    return BriefInputs(
        tuple(batches),
        tuple(unread),
        tuple(unavailable),
        size > policy.read_bytes * policy.broad_share or bool(unread),
    )


# A row longer than ``row_characters`` is cut here to fit the prompt, never in the record. The
# marker says so: KinTools' bare "[clipped]" was written into briefings as "the dialogue row is
# clipped", and sessions told the user the record was cut off while the source held the whole
# row (KinTools 0.9.5, task #186).
ROW_CUT = " [shortened in this briefing only; the full row is in the note's source]"


def note_block(
    note: dict[str, Any], label: str, rows: list[str], policy: BriefingPolicy, speech: SpeechPolicy
) -> str:
    """Preserve dated trust/status/wrongness; a row cut to fit is marked as this briefing's cut."""
    metadata = {
        "kind": note.get("kind"),
        "said_at": note.get("said_at"),
        "status": note.get("status", "active"),
        "checked": "WRONG" if note.get("wrong_open") else "not marked wrong",
        "trust_positive": note.get("trust_positive", 1),
        "trust_negative": note.get("trust_negative", 1),
        "author": note.get("author", "extracted"),
    }
    block = [f"[{label}] " + canonical(metadata).decode("utf-8"), str(note["text"])]
    for row in rows[: policy.source_rows]:
        cut = ROW_CUT if len(row) > policy.row_characters else ""
        block.append("> " + row[: policy.row_characters] + cut)
    return scrub("\n".join(block), speech)[0]
