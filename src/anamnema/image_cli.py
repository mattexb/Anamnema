"""``anamnema image``: keep, read, link, replace or discard one of the assistant's pictures.

Anamnema runs on one machine, so it reads and writes the configured
picture folder and the store directly. ``--images-config`` replaces the packaged policy, which names
no folder.
"""

import argparse
import logging
from pathlib import Path
from typing import Any

from anamnema.images import ENTITY_ROLES, ImageRecords
from anamnema.setup_config import SetupError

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
    """The ``image`` command's arguments."""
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


def image_action(args: argparse.Namespace, records: ImageRecords, instance: str) -> dict[str, Any]:
    """One picture record read, link, unlink or description, on the service; pictures are
    published, moved and let go elsewhere (``_publish``, ``_change_file``)."""
    if args.action == "list":
        return {"images": records.images(instance, args.kind)}
    if args.action == "find":
        _required(args, "query")
        return {"images": records.find(instance, args.query)}
    _required(args, "id")
    if args.action == "show":
        image, data = records.get(instance, args.id)
        if data is not None and args.out:
            args.out.write_bytes(data)
            image["written_to"] = str(args.out)
        return image
    if args.action in ("link", "unlink", "describe"):
        return _relate(args, records, instance)
    raise SetupError(f"image {args.action} is not a record read or link on the service")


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
