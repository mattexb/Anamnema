"""Saved web searches become memory with no hand on them.

The capture hook starts ``anamnema web-run`` detached after each new save, with the install's facts
folder, judge and memory arguments that the installer put on the hook's command line. The run takes
``chain.worker_lock`` in the capture folder without waiting: a run already holding it takes the new
capture in its next round, so the start exits at once. Each round extracts up to
``chain.chain_batch`` waiting captures with the judge and stores up to as many facts files through
``anamnema web-store``, which opens the stores the way every memory command does; rounds repeat
while either step did something. A round with a failed extraction, or a failed store, ends the run
and the rest waits for the next start."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import Field

from anamnema import process_start
from anamnema.file_lock import posix_lock
from anamnema.local_model import keyring_lookup
from anamnema.setup_config import Nonempty, SetupError, StrictModel, load_policy
from anamnema.speech_policy import speech_policy
from anamnema.web_capture import WebCapturePolicy, web_capture_policy
from anamnema.web_extract import (
    Outcome,
    WebExtractor,
    WebFolders,
    web_extract_policy,
    web_judge,
)
from anamnema.web_review import web_review_prompt

Extract = Callable[[int], list[Outcome]]
Store = Callable[[int], dict[str, Any]]
RUN_COMMAND = "web-run"
NOTHING_WAITING = "nothing waiting"


class WebChainPolicy(StrictModel):
    """One run at a time, its round size and the bounds of a store round."""

    worker_lock: Nonempty
    chain_batch: int = Field(gt=0)
    store_timeout_seconds: float = Field(gt=0, allow_inf_nan=False)
    max_output_bytes: int = Field(gt=0)


def web_chain_policy(path: Path | None = None) -> WebChainPolicy:
    """The packaged chain policy, or the one at ``path``.

    Raises:
        SetupError: When it cannot be read or does not validate.
    """
    return load_policy(
        WebChainPolicy, "web.json", path, "invalid web chain policy ({kind})", section="chain"
    )


def add_chain_arguments(parser: argparse.ArgumentParser) -> None:
    """What a run needs beside the capture folder; the installer writes them on the hook."""
    parser.add_argument("--facts-dir", type=Path)
    parser.add_argument("--judge-config", type=Path)
    parser.add_argument("--instance")
    parser.add_argument("--chain-executable", type=Path)
    parser.add_argument(
        "--store-arg", action="append", default=[], help="one argument of web-store (repeatable)"
    )


def chain_ready(args: argparse.Namespace) -> bool:
    """Whether the hook was given everything a run needs."""
    return all(
        getattr(args, name, None) is not None
        for name in ("facts_dir", "judge_config", "instance", "chain_executable")
    )


def chain_command(args: argparse.Namespace) -> list[str]:
    """The ``web-run`` command with the same capture folder, judge and memory arguments."""
    command = [
        str(args.chain_executable),
        RUN_COMMAND,
        "--web-dir",
        str(args.web_dir),
        "--facts-dir",
        str(args.facts_dir),
        "--judge-config",
        str(args.judge_config),
        "--instance",
        str(args.instance),
        "--chain-executable",
        str(args.chain_executable),
    ]
    return command + [f"--store-arg={value}" for value in args.store_arg]


def start_chain(args: argparse.Namespace) -> bool:
    """Start ``web-run`` detached; False when it could not start (the next save retries)."""
    try:
        process_start.start(
            chain_command(args),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        return False
    return True


def run_chain(
    web_dir: Path, capture: WebCapturePolicy, policy: WebChainPolicy, steps: tuple[Extract, Store]
) -> dict[str, Any]:
    """Extract and store until nothing waits, unless another run holds the lock.

    Once unlocked, a run that stopped with nothing waiting looks again: a capture saved after its
    last round, whose own start found the lock held, would otherwise wait for the next save
    (review W-7).
    """
    web_dir.mkdir(parents=True, exist_ok=True)
    while True:
        result = _locked(web_dir, capture, policy, steps)
        if result.get("stopped") != NOTHING_WAITING or not any(web_dir.glob("*/*.json")):
            return result


def _locked(
    web_dir: Path, capture: WebCapturePolicy, policy: WebChainPolicy, steps: tuple[Extract, Store]
) -> dict[str, Any]:
    descriptor = os.open(web_dir / policy.worker_lock, os.O_WRONLY | os.O_CREAT, capture.file_mode)
    try:
        try:
            fcntl = posix_lock("the web capture chain")
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"running": True}
        return _rounds(policy.chain_batch, *steps)
    finally:
        os.close(descriptor)


def _rounds(batch: int, extract: Extract, store: Store) -> dict[str, Any]:
    totals = {"rounds": 0, "extracted": 0, "failed": 0, "files": 0, "notes": 0}
    stopped = NOTHING_WAITING
    while True:
        outcomes = extract(batch)
        totals["rounds"] += 1
        totals["extracted"] += sum(1 for o in outcomes if not o.error)
        totals["failed"] += sum(1 for o in outcomes if o.error)
        try:
            stored = store(batch)
        except SetupError as exc:
            stopped = f"the store round failed: {exc}"
            break
        totals["files"] += int(stored.get("files", 0))
        totals["notes"] += int(stored.get("notes", 0))
        if any(o.error for o in outcomes):
            stopped = "an extraction failed; the rest waits for the next start"
            break
        if not outcomes and not stored.get("files"):
            break
    return {**totals, "stopped": stopped}


def store_round(args: argparse.Namespace, policy: WebChainPolicy) -> Store:
    """One ``web-store`` call per round, through the installed memory command.

    Raises:
        SetupError: From the returned step, when the call fails or its answer is not JSON.
    """

    def store(limit: int) -> dict[str, Any]:
        if not any(args.facts_dir.glob("*/*.json")):
            return {"files": 0, "notes": 0}
        command = [
            str(args.chain_executable),
            "web-store",
            "--instance",
            str(args.instance),
            *args.store_arg,
            "--facts-dir",
            str(args.facts_dir),
            "--limit",
            str(limit),
        ]
        try:
            done = process_start.run(
                command,
                capture_output=True,
                timeout=policy.store_timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SetupError(f"web-store did not finish ({type(exc).__name__})") from exc
        if done.returncode != 0 or len(done.stdout) > policy.max_output_bytes:
            raise SetupError(f"web-store exited {done.returncode}")
        try:
            answer: dict[str, Any] = json.loads(done.stdout)
        except ValueError as exc:
            raise SetupError("web-store answered no JSON") from exc
        return answer

    return store


def chain_starter(args: argparse.Namespace) -> Callable[[], str | None]:
    """What the capture hook calls after a save: start a run, or say why none will."""

    def start() -> str | None:
        if not chain_ready(args):
            return "Web search saved; no judge is configured, so it waits for web-extract"
        if not start_chain(args):
            return "Web search saved; its extraction did not start and waits for the next save"
        return None

    return start


def run_web_kick(args: argparse.Namespace) -> dict[str, Any]:
    """Start a detached run when a saved search still waits, as a session ends.

    A run stopped by a failed round leaves its captures for the next save; a session that saves
    no more searches would leave them waiting. Nothing to answer: the session is over.
    """
    if chain_ready(args) and any(args.web_dir.glob("*/*.json")):
        start_chain(args)
    return {}


def add_web_run(parser: argparse.ArgumentParser) -> None:
    """``anamnema web-run --web-dir DIR`` and the chain arguments; the capture hook starts it.
    ``web-kick``, the session-end hook, takes the same."""
    parser.add_argument("--web-dir", type=Path, required=True)
    add_chain_arguments(parser)


def run_web_run(args: argparse.Namespace) -> dict[str, Any]:
    """Extract and store every waiting web search, one run at a time.

    Raises:
        SetupError: When an argument is missing or a policy or the judge cannot be read.
    """
    if not chain_ready(args):
        raise SetupError(
            "web-run needs --facts-dir, --judge-config, --instance, --chain-executable"
        )
    capture, chain = web_capture_policy(), web_chain_policy()
    extract_policy, prompt = web_extract_policy()
    extractor = WebExtractor(
        WebFolders(args.web_dir, args.facts_dir),
        (capture, extract_policy, prompt),
        web_judge(args.judge_config, extract_policy, keyring_lookup(args)),
        speech_policy(),
        review_prompt=web_review_prompt(extract_policy),
    )
    return run_chain(args.web_dir, capture, chain, (extractor.run, store_round(args, chain)))
