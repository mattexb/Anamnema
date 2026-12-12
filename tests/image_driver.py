"""Drive ``ImageRecords`` the way the service and the client do, for tests of the records
themselves: paste actions on the waiting folder, a publish, a kind change or discard in its
steps (plan, new file, record, release), and the record actions ``image_action`` answers."""

import argparse
from pathlib import Path
from typing import Any

from anamnema.image_cli import image_action
from anamnema.image_policy import ImagePolicy
from anamnema.images import ImageRecords
from anamnema.images_capture import PasteCapture
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import SetupError
from anamnema.speech_policy import SpeechPolicy

PASTE_ACTIONS = ("pending", "keep", "drop")


def required(args: argparse.Namespace, *names: str) -> None:
    missing = [f"--{name}" for name in names if not getattr(args, name.replace("-", "_"))]
    if missing:
        raise SetupError(f"image {args.action} needs {', '.join(missing)}")


def read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise SetupError(f"image: reading {path}: {exc}") from exc


def run_image(
    args: argparse.Namespace,
    store: Any,
    encoder: CPUEncoder,
    policies: tuple[ImagePolicy, SpeechPolicy],
) -> dict[str, Any]:
    """One image action for ``args.instance``, as the memory service would run it."""
    instance = str(args.instance)
    records = ImageRecords(store, policies[0], encoder, policies[1])
    if args.action in PASTE_ACTIONS:
        return paste(args, records, instance)
    records.ensure_schema()
    if args.action == "add":
        required(args, "file", "kind")
        others = tuple(name.strip().lower() for name in args.shared_with.split(",") if name.strip())
        data = read(args.file)
        return records.add(
            instance, data, args.kind, args.description, args.origin, args.session, others
        )
    if args.action in ("replace", "rekind", "discard"):
        required(args, "id")
    if args.action == "replace":
        required(args, "file")
        return records.replace(instance, args.id, read(args.file), args.description, args.origin)
    if args.action == "rekind":
        required(args, "reason", "kind")
        return rekind(records, instance, args.id, args.kind, args.reason)
    if args.action == "discard":
        required(args, "reason")
        records.removals = []
        done = records.discard(instance, args.id, args.reason)
        for relative in records.removals:
            records.release(relative)
        return done
    return image_action(args, records, instance)


def paste(args: argparse.Namespace, records: ImageRecords, instance: str) -> dict[str, Any]:
    """List, keep or drop the pasted pictures waiting for a decision."""
    capture = PasteCapture(records.policy)
    if args.action == "pending":
        return {
            "pending": [
                {"sha256": p.sha256, "file": str(p.path), "session": p.session, "at": p.at}
                for p in capture.pending()
            ]
        }
    required(args, "pending")
    item, picture = capture.take(args.pending)
    if args.action == "drop":
        required(args, "reason")
        capture.decide(item)
        return {"sha256": item.sha256, "dropped": True, "reason": args.reason}
    required(args, "kind", "description")
    records.ensure_schema()
    kept = records.add(
        instance, picture.data, args.kind, args.description, "pasted by the owner", item.session
    )
    capture.decide(item)
    return kept


def rekind(
    records: ImageRecords, instance: str, image_id: str, kind: str, reason: str
) -> dict[str, Any]:
    """A kind change in the service's steps: plan, new file, record, release."""
    plan = records.rekind_plan(instance, image_id, kind)
    records.stage_rekind(plan)
    done = records.commit_rekind(plan, reason)
    records.release(str(done["released"]))
    return done
