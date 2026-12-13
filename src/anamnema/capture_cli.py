"""Prepare manual capture before credentials; apply reuses verified archive and graph services."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anamnema.archive_models import Snapshot, digest
from anamnema.capture_selection import CaptureSelection, select_capture
from anamnema.card_growth import CardGrowth, growth_policy
from anamnema.card_policy import card_policy
from anamnema.graph_store import GraphStore
from anamnema.ingest_config import archive_settings
from anamnema.judge_config import judge_deployment, judge_policy
from anamnema.local_model import keyring_lookup
from anamnema.marked_capture import (
    CaptureMark,
    CapturePolicy,
    capture_policy,
    captured_marks,
)
from anamnema.memory_config import load_memory
from anamnema.model_choice import judge_for
from anamnema.native_judge import NativeJudge
from anamnema.setup_config import SetupError
from anamnema.speech_policy import SpeechPolicy, speech_policy
from anamnema.substrates.claude import ClaudeAdapter


@dataclass(frozen=True)
class CaptureInput:
    """One stable source capture and its fully validated, content-free preview counts."""

    snapshot: Snapshot
    marks: tuple[CaptureMark, ...]
    policy: CapturePolicy
    speech: SpeechPolicy
    whole: bool
    last_turn: bool = False
    selection: CaptureSelection | None = None

    def preview(self, apply: bool) -> dict[str, Any]:
        """No archive verification or storage is implied by preparation, even on an empty apply."""
        return {
            "mode": "apply" if apply else "dry-run",
            "marks": len(self.marks),
            "whole": self.whole,
            "last_turn": self.last_turn,
            "selection_pinned": self.selection is not None,
            "sources_verified": False,
            "graph_written": False,
            "notes_model_calls": 0,
            "source_sha256": self.snapshot.sha256,
            "source_marks_digest": digest([mark.id for mark in self.marks]),
        }


def add_capture_arguments(command: argparse.ArgumentParser) -> None:
    """Capture owns its source selection; no model-file option is needed."""
    command.add_argument("--file", type=Path, required=True)
    command.add_argument("--session", required=True)
    command.add_argument("--capture-config", type=Path)
    command.add_argument(
        "--growth-judge-config",
        type=Path,
        help="native judge deployment: a fact(<name>) line then joins the card it names",
    )
    command.add_argument("--growth-config", type=Path)
    scope = command.add_mutually_exclusive_group()
    scope.add_argument("--whole", action="store_true", help="include earlier closed stretches")
    scope.add_argument("--last-turn", action="store_true", help="select the latest owner turn")
    scope.add_argument("--selection", help="pinned range JSON containing source coordinates only")
    mode = command.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="preview without credentials or services"
    )
    mode.add_argument(
        "--apply", action="store_true", help="verify sources, capture and place notes"
    )
    command.add_argument(
        "--finish",
        action="store_true",
        help="with --apply: look up every part sent before, finish the accepted ones and send "
        "the rest",
    )
    command.add_argument(
        "--journal-dir",
        type=Path,
        help="where this machine keeps its submission journal (default: the user state folder)",
    )


def prepare_capture(args: argparse.Namespace) -> CaptureInput:
    """Invalid input/catalogues cannot trigger keyring, network or encoder calls."""
    policy, speech = capture_policy(args.capture_config), speech_policy(args.speech_config)
    memory = load_memory(args.memory_config)
    if policy.max_text_characters > memory.max_note_characters:
        raise SetupError("capture text bound exceeds graph bound")
    selected = getattr(args, "selection", None)
    # A pinned selection is a queued capture of a transcript its host is still writing.
    snapshot = ClaudeAdapter(archive_settings(args.archive_config)).read(
        args.file, args.instance, args.session, live=selected is not None
    )
    selection = None
    if selected is not None:
        if args.whole or args.last_turn:
            raise SetupError("pinned capture selection cannot mix with moving selection modes")
        try:
            selection = CaptureSelection.model_validate_json(selected)
        except ValueError as exc:
            raise SetupError("invalid pinned capture selection") from exc
        if selection.instance != args.instance or selection.session != args.session:
            raise SetupError("capture selection belongs to another assistant/session")
        snapshot = select_capture(snapshot, selection, policy, speech)
    marks = captured_marks(
        snapshot,
        policy,
        speech,
        whole=args.whole or selection is not None,
        last_turn=args.last_turn,
    )
    return CaptureInput(snapshot, marks, policy, speech, args.whole, args.last_turn, selection)


def card_grower(
    args: argparse.Namespace, judge_config: Path | None
) -> Callable[[GraphStore, str], CardGrowth] | None:
    """Card growth on the native judge ``judge_config`` names, for a store and an instance; None
    without one: no judge is ever found implicitly."""
    if judge_config is None:
        return None
    policy = judge_policy(None)
    deployment = judge_deployment(
        judge_config,
        policy.max_input_bytes,
        "growth judge configuration cannot be read or validated",
    )
    judge = judge_for("card-growth", lambda: NativeJudge(deployment, policy), keyring_lookup(args))
    policies = (
        card_policy(getattr(args, "cards_config", None)),
        growth_policy(getattr(args, "growth_config", None)),
        speech_policy(getattr(args, "speech_config", None)),
    )
    return lambda store, instance: CardGrowth(store, judge, policies, instance)
