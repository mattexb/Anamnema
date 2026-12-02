"""Pasted pictures waiting for a keep decision.

Ported from KinTools (7b8d1c9, alignment feature 10, 2026-11-28): ``images_capture.py`` (issue
#76). A picture the owner pastes reaches the
transcript as a base64 image block on the owner's message, with ``imagePasteIds``; Claude Code's
own copy vanishes. At each turn end the Stop hook reads the transcript lines written since the
last turn and saves each new pasted picture, bytes only, to ``<pending_dir>/<session>/<sha256>.
<ext>`` with a sidecar naming its record and time. Nothing is described or indexed here: the
assistant keeps a picture (kind and description) or drops it, and the hook blocks the turn until
it has. Local, so a paste is never lost while the picture folder is out of reach.
"""

import base64
import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from anamnema.image_policy import ImagePolicy, Picture, recognise
from anamnema.setup_config import SetupError

LOGGER = logging.getLogger(__name__)
PASTE_MARK = b'"imagePasteIds"'
DECIDED = "decided.txt"
SIDECAR_SUFFIX = ".json"


@dataclass(frozen=True)
class Pending:
    """One pasted picture waiting for a decision."""

    sha256: str
    path: Path
    session: str
    record: str
    at: str


def _pasted(record: dict[str, Any]) -> Iterator[bytes]:
    """The pictures the owner pasted into one transcript record."""
    if record.get("type") != "user" or not record.get("imagePasteIds"):
        return
    message = record.get("message")
    content = cast(dict[str, Any], message).get("content") if isinstance(message, dict) else None
    for block in cast(list[Any], content) if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue
        item = cast(dict[str, Any], block)
        source = item.get("source")
        if item.get("type") != "image" or not isinstance(source, dict):
            continue
        origin = cast(dict[str, Any], source)
        if origin.get("type") != "base64":
            continue
        try:
            yield base64.b64decode(str(origin.get("data") or ""), validate=True)
        except ValueError:
            continue


class PasteCapture:
    """The assistant's waiting folder: what was pasted, and what it already decided."""

    def __init__(self, policy: ImagePolicy) -> None:
        if policy.pending_dir is None:
            raise SetupError("images: no pending_dir is configured (config/images.json)")
        self.policy = policy
        self.root = policy.pending_dir

    def capture(self, session: str, transcript: Path) -> int:
        """Save the pictures pasted since the last turn end; how many were new."""
        folder = self.root / session
        offset_file = self.root / f"{session}.offset"
        saved = 0
        try:
            size = transcript.stat().st_size
            # A session met for the first time starts at its current end: a turn-end hook never
            # reads a whole transcript; earlier pastes stay in it.
            start = int(offset_file.read_text(encoding="utf-8")) if offset_file.is_file() else size
            # A transcript trimmed below the offset is read again; saved pictures dedupe.
            start = 0 if start > size else start
            decided = self._decided()
            with transcript.open("rb") as handle:
                handle.seek(start)
                # Lines written while reading are read again next time from ``size``; a
                # half-written one fails to parse now, and a picture seen twice dedupes.
                for raw in handle:
                    saved += self._from_line(raw, folder, session, decided)
            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
            offset_file.write_text(str(size), encoding="utf-8")
        except (OSError, ValueError) as exc:
            raise SetupError(f"images: capture from {transcript}: {exc}") from exc
        return saved

    def _from_line(self, raw: bytes, folder: Path, session: str, decided: set[str]) -> int:
        if PASTE_MARK not in raw:
            return 0
        try:
            record = json.loads(raw)
        except ValueError:
            return 0
        if not isinstance(record, dict):
            return 0
        line = cast(dict[str, Any], record)
        return sum(
            self._keep_waiting(folder, data, session, line, decided) for data in _pasted(line)
        )

    def _keep_waiting(
        self, folder: Path, data: bytes, session: str, record: dict[str, Any], decided: set[str]
    ) -> int:
        try:
            picture = recognise(data, self.policy)
        except SetupError:
            return 0
        path = folder / f"{picture.sha256}.{picture.ext}"
        if picture.sha256 in decided or path.is_file():
            return 0
        sidecar = {"session": session, "record": record.get("uuid"), "at": record.get("timestamp")}
        try:
            folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            path.write_bytes(data)
            path.with_suffix(SIDECAR_SUFFIX).write_text(json.dumps(sidecar), encoding="utf-8")
        except OSError as exc:
            raise SetupError(f"images: saving {path}: {exc}") from exc
        return 1

    def pending(self, session: str | None = None) -> list[Pending]:
        """The pictures still waiting, oldest first; every session's unless one is named."""
        folders = [self.root / session] if session else sorted(self.root.glob("*/"))
        found: list[Pending] = []
        for folder in folders:
            for sidecar in sorted(folder.glob("*.json")) if folder.is_dir() else []:
                meta = cast(dict[str, Any], json.loads(sidecar.read_text(encoding="utf-8")))
                pictures = [
                    p for p in folder.glob(f"{sidecar.stem}.*") if p.suffix != SIDECAR_SUFFIX
                ]
                if pictures:
                    found.append(
                        Pending(
                            sidecar.stem,
                            pictures[0],
                            str(meta.get("session") or folder.name),
                            str(meta.get("record") or ""),
                            str(meta.get("at") or ""),
                        )
                    )
        return sorted(found, key=lambda p: p.at)

    def take(self, sha256: str) -> tuple[Pending, Picture]:
        """A waiting picture and its bytes."""
        for item in self.pending():
            if item.sha256 == sha256:
                return item, recognise(item.path.read_bytes(), self.policy)
        raise SetupError(f"image: no pasted picture {sha256} is waiting")

    def decide(self, item: Pending) -> None:
        """Remember the decision and clear the waiting copy."""
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (self.root / DECIDED).open("a", encoding="utf-8") as handle:
            handle.write(item.sha256 + "\n")
        item.path.unlink(missing_ok=True)
        item.path.with_suffix(SIDECAR_SUFFIX).unlink(missing_ok=True)

    def _decided(self) -> set[str]:
        path = self.root / DECIDED
        if not path.is_file():
            return set()
        return set(path.read_text(encoding="utf-8").split())


def stop_line(payload: dict[str, Any], policy: ImagePolicy | None, instance: str) -> str:
    """At a turn end: save new pastes and return the reminder while any wait, else "".
    Never raises: a capture that fails is logged, and the transcript keeps the picture."""
    session = str(payload.get("session_id") or "")
    transcript = Path(str(payload.get("transcript_path") or ""))
    if policy is None or policy.pending_dir is None or not session or not transcript.is_file():
        return ""
    capture = PasteCapture(policy)
    try:
        saved = capture.capture(session, transcript)
        waiting = len(capture.pending(session))
    except (OSError, ValueError) as exc:
        LOGGER.warning("images: paste capture for %s failed: %s", session, exc)
        return ""
    if saved:
        LOGGER.info("images: %d pasted picture(s) saved to wait for %s", saved, session)
    return reminder(waiting, instance) if waiting else ""


def reminder(count: int, instance: str) -> str:
    """The Stop line while pictures wait."""
    return (
        f"Memory: {count} pasted picture(s) wait for a decision: anamnema image pending "
        f"--instance {instance}, then image keep --pending <sha256> --kind <kind> "
        '--description "<what it shows>" or image drop --pending <sha256> --reason "<why not>"'
    )
