"""``anamnema image``: keep, read, link, replace or discard one of the assistant's pictures.

Ported from the source project (7b8d1c9, alignment feature 10, 2026-11-28): ``cli/images.py``, with the
same actions and flags. Anamnema runs on one machine, so it reads and writes the configured
picture folder and the store directly; the source project's remote route through the memory service is not
needed. ``--images-config`` replaces the packaged policy, which names no folder.
"""

import argparse
import logging
from pathlib import Path
from typing import Any

from anamnema.graph_store import GraphStore
from anamnema.image_policy import ImagePolicy
from anamnema.images import ENTITY_ROLES, ImageRecords
from anamnema.images_capture import PasteCapture
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import SetupError
from anamnema.speech_policy import SpeechPolicy

LOGGER = logging.getLogger(__name__)
ACTIONS = (
    "add",
    "show",
    "list",
    "find",
    "link",
    "replace",
    "discard",
    "rekind",
    "describe",
    "unlink",
    "pending",
    "keep",
    "drop",
)
# Actions on the local waiting folder of pasted pictures (``images_capture``).
PASTE_ACTIONS = ("pending", "keep", "drop")


def add_image_arguments(image: argparse.ArgumentParser) -> None:
    """The ``image`` command's arguments, as the source project names them."""
    image.add_argument("action", choices=ACTIONS)
    image.add_argument("--id", help="The picture (show, link, replace, discard)")
    image.add_argument("--file", type=Path, help="The picture file (add, replace)")
    image.add_argument("--kind", help="Its folder: identity, screenshot or a new one (add, list)")
    image.add_argument("--description", default="", help="What it shows (add, replace)")
    image.add_argument("--origin", default="added by hand", help="How it reached the assistant")
    image.add_argument("--session", help="The session it was seen in")
    image.add_argument("--note", help="The note it belongs with (link)")
    image.add_argument("--entity", help="The entity it relates to (link, with --role)")
    image.add_argument(
        "--role",
        choices=ENTITY_ROLES,
        help="taken_for: what it was taken to show; appears_in: what it caught (link --entity)",
    )
    image.add_argument("--reason", help="Why it is no longer kept (discard, rekind, drop)")
    image.add_argument("--out", type=Path, help="Write the picture here (show)")
    image.add_argument("--pending", help="A pasted picture waiting, by sha256 (keep, drop)")
    image.add_argument("--query", help="What the picture shows, in words (find)")
    image.add_argument(
        "--shared-with", default="", help="Instances who hold it too, comma-separated (add)"
    )


def _required(args: argparse.Namespace, *names: str) -> None:
    missing = [f"--{name}" for name in names if not getattr(args, name.replace("-", "_"))]
    if missing:
        raise SetupError(f"image {args.action} needs {', '.join(missing)}")


def _read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise SetupError(f"image: reading {path}: {exc}") from exc


def run_image(
    args: argparse.Namespace,
    store: GraphStore,
    encoder: CPUEncoder,
    policies: tuple[ImagePolicy, SpeechPolicy],
) -> dict[str, Any]:
    """Run one image action for this instance and say what it did; ``policies`` are the
    picture policy and the speech policy whose secret check every description passes."""
    instance = str(args.instance)
    records = ImageRecords(store, policies[0], encoder, policies[1])
    if args.action in PASTE_ACTIONS:
        result = _paste(args, records, instance)
        LOGGER.info("image %s %s: %s", args.action, instance, args.pending)
        return result
    records.ensure_schema()
    result = _act(args, records, instance)
    LOGGER.info("image %s %s: %s", args.action, instance, result.get("id"))
    return result


def _paste(args: argparse.Namespace, records: ImageRecords, instance: str) -> dict[str, Any]:
    """List, keep or drop the pasted pictures waiting for a decision."""
    capture = PasteCapture(records.policy)
    if args.action == "pending":
        return {
            "pending": [
                {"sha256": p.sha256, "file": str(p.path), "session": p.session, "at": p.at}
                for p in capture.pending()
            ]
        }
    _required(args, "pending")
    item, picture = capture.take(args.pending)
    if args.action == "drop":
        _required(args, "reason")
        capture.decide(item)
        return {"sha256": item.sha256, "dropped": True, "reason": args.reason}
    _required(args, "kind", "description")
    records.ensure_schema()
    kept = records.add(
        instance, picture.data, args.kind, args.description, "pasted by the owner", item.session
    )
    capture.decide(item)
    return kept


def _act(args: argparse.Namespace, records: ImageRecords, instance: str) -> dict[str, Any]:
    if args.action in ("add", "list", "find"):
        return _gather(args, records, instance)
    _required(args, "id")
    if args.action == "show":
        image, data = records.get(instance, args.id)
        if data is not None and args.out:
            args.out.write_bytes(data)
            image["written_to"] = str(args.out)
        return image
    if args.action in ("link", "unlink", "describe"):
        return _relate(args, records, instance)
    if args.action == "replace":
        _required(args, "file")
        return records.replace(instance, args.id, _read(args.file), args.description, args.origin)
    _required(args, "reason")
    if args.action == "rekind":
        _required(args, "kind")
        return records.rekind(instance, args.id, args.kind, args.reason)
    return records.discard(instance, args.id, args.reason)


def _gather(args: argparse.Namespace, records: ImageRecords, instance: str) -> dict[str, Any]:
    if args.action == "add":
        _required(args, "file", "kind")
        others = tuple(name.strip().lower() for name in args.shared_with.split(",") if name.strip())
        return records.add(
            instance,
            _read(args.file),
            args.kind,
            args.description,
            args.origin,
            args.session,
            others,
        )
    if args.action == "list":
        return {"images": records.images(instance, args.kind)}
    _required(args, "query")
    return {"images": records.find(instance, args.query)}


def _relate(args: argparse.Namespace, records: ImageRecords, instance: str) -> dict[str, Any]:
    if args.action == "link" and args.entity:
        _required(args, "role")
        records.link_entity(instance, args.id, args.entity, args.role)
        return {"id": args.id, "entity": args.entity, "role": args.role, "linked": True}
    if args.action == "link":
        _required(args, "note")
        records.link_note(instance, args.id, args.note)
        return {"id": args.id, "note": args.note, "linked": True}
    if args.action == "describe":
        _required(args, "description")
        return records.describe(instance, args.id, args.description)
    _required(args, "note")
    removed = records.unlink_note(instance, args.id, args.note)
    return {"id": args.id, "note": args.note, "removed": removed}
