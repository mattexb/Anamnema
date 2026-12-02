"""A saved web result turned into facts, off the conversation (web memory, part 2).

Ported from the source project (``web_extract.py``, 2026-11-29). A worker claims one capture by renaming it
into its session's ``claimed`` folder, so two workers never read the same one, and a claim older
than ``claim_seconds`` is taken back. The model is the install's own judge (``NativeJudge``):
tool-free, hook-free, no session kept, answering a strict schema, so it can only read the result
and answer. The prompt's rule not to obey the page is needed, but the enforcement is that it can
do nothing else, and that its answer is checked before anything is written.

Each fact gets a stable id (the capture's id, its place and its text), so a run repeated after a
crash writes the same facts again, never a second set. The facts file is written whole or not at
all; only then is the capture moved to ``done``. A failed run puts the capture back with its
error and attempt count; after ``max_attempts`` it moves to ``stuck``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import time
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import Field, ValidationError

from anamnema.judge_config import JudgeConfig, judge_policy
from anamnema.native_judge import Judgement, NativeJudge
from anamnema.setup_config import Nonempty, SetupError, StrictModel
from anamnema.speech import scrub_prose
from anamnema.speech_policy import SpeechPolicy, speech_policy
from anamnema.web_capture import (
    CAPTURE_SUFFIX,
    TEMPORARY_SUFFIX,
    WebCapturePolicy,
    web_capture_policy,
)
from anamnema.web_review import reviewed, web_review_prompt

ATTEMPTS_SUFFIX = ".attempts"
WEB_FETCH = "WebFetch"
Basis = Literal["quoted", "search answer", "fetch answer"]


class WebExtractPolicy(StrictModel):
    """The prompt, the folders and the bounds of extraction."""

    prompt_file: Nonempty
    facts_folder: Nonempty
    claimed_folder: Nonempty
    done_folder: Nonempty
    stuck_folder: Nonempty
    bases: dict[Nonempty, tuple[Basis, ...]]
    failed_code: int = Field(gt=0)
    max_attempts: int = Field(gt=0)
    claim_seconds: float = Field(gt=0, allow_inf_nan=False)
    max_facts: int = Field(gt=0)
    max_input_bytes: int = Field(gt=0)
    max_error_characters: int = Field(gt=0)
    review_prompt_file: Nonempty | None = None


class WebFact(StrictModel):
    """One fact as the model gives it."""

    text: Nonempty
    source: Nonempty
    basis: Basis
    date: Nonempty


class WebFacts(StrictModel):
    """The model's whole answer for one capture."""

    facts: tuple[WebFact, ...]


class Judge(Protocol):
    """What extraction needs of a model: a strict answer to one prompt."""

    def judge[AnswerT: StrictModel](self, prompt: str, schema: type[AnswerT]) -> Judgement[AnswerT]:
        """One structured answer.

        Raises:
            SetupError: When the model fails or its answer does not fit.
        """
        ...


@dataclass(frozen=True)
class Outcome:
    """What one capture's run ended in."""

    capture: str
    facts: int
    error: str = ""


def web_extract_policy(path: Path | None = None) -> tuple[WebExtractPolicy, str]:
    """The packaged extraction policy and its prompt, or the policy at ``path``.

    Raises:
        SetupError: When either cannot be read or the policy does not validate.
    """
    try:
        text = (
            path.read_text(encoding="utf-8")
            if path
            else files("anamnema").joinpath("config/web.json").read_text(encoding="utf-8")
        )
        policy = WebExtractPolicy.model_validate_json(json.dumps(json.loads(text)["extract"]))
        folder = path.parent if path else files("anamnema").joinpath("config")
        prompt = folder.joinpath(policy.prompt_file).read_text(encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        raise SetupError(f"invalid web extract policy ({type(exc).__name__})") from exc
    return policy, prompt


def source_line(record: dict[str, Any]) -> str:
    """What the prompt names as the result's source: the search words, or the page and question."""
    given: dict[str, Any] = record.get("input") or {}
    if record.get("tool") == WEB_FETCH:
        return f"FETCH OF {given.get('url', '')} FOR: {given.get('prompt', '')}"
    return f"SEARCH: {given.get('query', '')}"


def fact_id(capture: str, place: int, text: str) -> str:
    """The stable id of one fact of one capture."""
    return hashlib.sha256(f"{capture}:{place}:{text}".encode()).hexdigest()


@dataclass(frozen=True)
class WebFolders:
    """Where captures wait and where their facts go."""

    pending: Path
    facts: Path


class WebExtractor:
    """Claims waiting captures, runs the model on each, writes its facts."""

    def __init__(
        self,
        folders: WebFolders,
        policies: tuple[WebCapturePolicy, WebExtractPolicy, str],
        judge: Judge,
        speech: SpeechPolicy,
        *,
        review_prompt: str | None = None,
    ) -> None:
        """Captures under ``folders.pending``, facts under ``folders.facts``.

        ``policies`` is the capture policy (its file mode), the extraction policy and its prompt.
        ``review_prompt`` (``web_review``) checks each fact against the whole answer; without it
        the facts are kept as split.
        """
        self._folders = folders
        self._capture, self._policy, self._prompt = policies
        self._judge = judge
        self._speech = speech
        self._review_prompt = review_prompt

    def waiting(self) -> list[Path]:
        """Captures ready to claim, oldest first, stale claims taken back first."""
        self._reclaim()
        root = self._folders.pending
        found = list(root.glob(f"*/*{CAPTURE_SUFFIX}")) if root.is_dir() else []
        return sorted(found, key=lambda path: path.stat().st_mtime)

    def _reclaim(self) -> None:
        limit = time.time() - self._policy.claim_seconds
        pattern = f"*/{self._policy.claimed_folder}/*{CAPTURE_SUFFIX}"
        for claimed in self._folders.pending.glob(pattern):
            if claimed.stat().st_mtime < limit:
                claimed.replace(claimed.parent.parent / claimed.name)

    def run(self, limit: int) -> list[Outcome]:
        """Extract up to ``limit`` waiting captures, one at a time."""
        outcomes: list[Outcome] = []
        for path in self.waiting()[:limit]:
            claimed = self._claim(path)
            if claimed is not None:
                outcomes.append(self._one(claimed))
        return outcomes

    def _claim(self, path: Path) -> Path | None:
        folder = path.parent / self._policy.claimed_folder
        folder.mkdir(exist_ok=True)
        target = folder / path.name
        try:
            path.replace(target)
        except FileNotFoundError:
            return None  # another worker took it first
        os.utime(target)
        return target

    def _one(self, claimed: Path) -> Outcome:
        record = json.loads(claimed.read_text(encoding="utf-8"))
        capture = str(record["id"])
        try:
            facts = self.extract(record)
            self._write_facts(record, facts)
        except SetupError as exc:
            reason = scrub_prose(str(exc), self._speech)[0][: self._policy.max_error_characters]
            self._failed(claimed, reason)
            return Outcome(capture, 0, reason)
        self._finish(claimed)
        return Outcome(capture, len(facts))

    def extract(self, record: dict[str, Any]) -> list[dict[str, str]]:
        """The facts the model reads in one capture, checked against the tool's bases.

        Raises:
            SetupError: When the model fails or its answer does not fit.
        """
        if int(record.get("code") or 0) >= self._policy.failed_code:
            return []  # a failed fetch says nothing about the world; its code stays on the capture
        prompt = self._prompt.format(source=source_line(record), text=record["result"])
        answer = self._judge.judge(prompt, WebFacts).answer
        facts = self._checked(answer, str(record.get("tool")))
        if self._review_prompt is None:
            return facts
        # Placeholders filled one by one: the answer's own text may hold braces.
        review = self._review_prompt.replace("{source}", source_line(record))
        review = review.replace("{text}", str(record["result"]))
        return reviewed(facts, review, self._judge, self._speech)

    def _checked(self, answer: WebFacts, tool: str) -> list[dict[str, str]]:
        if len(answer.facts) > self._policy.max_facts:
            raise SetupError("web: the answer has more facts than the limit")
        allowed = self._policy.bases.get(tool, ())
        facts: list[dict[str, str]] = []
        for fact in answer.facts:
            if fact.basis not in allowed:
                raise SetupError(f"web: basis {fact.basis!r} is not one {tool} has")
            given = fact.model_dump()
            facts.append({key: scrub_prose(str(v), self._speech)[0] for key, v in given.items()})
        return facts

    def _write_facts(self, record: dict[str, Any], facts: list[dict[str, str]]) -> None:
        capture = str(record["id"])
        given: dict[str, Any] = record.get("input") or {}
        kept: dict[str, Any] = {
            "capture": capture,
            "session": record.get("session"),
            "agent": record.get("agent"),
            "tool": record.get("tool"),
            "at": record.get("at"),
            "facts": [{"id": fact_id(capture, n, f["text"]), **f} for n, f in enumerate(facts)],
        }
        if record.get("tool") == WEB_FETCH:
            kept["fetch"] = given.get("url", "")
            kept["fetch_prompt"] = given.get("prompt", "")
        folder = self._folders.facts / str(record.get("session"))
        target = folder / f"{capture}{CAPTURE_SUFFIX}"
        temporary = target.with_suffix(TEMPORARY_SUFFIX)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
            descriptor = os.open(temporary, flags, self._capture.file_mode)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(kept, handle, ensure_ascii=False)
            temporary.replace(target)
        except OSError as exc:
            with contextlib.suppress(OSError):
                temporary.unlink()
            raise SetupError(f"web: the facts of {capture} cannot be written") from exc

    @staticmethod
    def _tries_file(claimed: Path) -> Path:
        """The attempts of a capture, kept in its session folder while it is retried."""
        return claimed.parent.parent / f"{claimed.stem}{ATTEMPTS_SUFFIX}"

    def _finish(self, claimed: Path) -> None:
        done = claimed.parent.parent / self._policy.done_folder
        done.mkdir(exist_ok=True)
        claimed.replace(done / claimed.name)
        self._tries_file(claimed).unlink(missing_ok=True)

    def _failed(self, claimed: Path, reason: str) -> None:
        tries_file = self._tries_file(claimed)
        tries: list[dict[str, Any]] = (
            json.loads(tries_file.read_text(encoding="utf-8")) if tries_file.is_file() else []
        )
        tries.append({"at": time.time(), "error": reason})
        session = claimed.parent.parent
        if len(tries) >= self._policy.max_attempts:
            stuck = session / self._policy.stuck_folder
            stuck.mkdir(exist_ok=True)
            (stuck / tries_file.name).write_text(json.dumps(tries), encoding="utf-8")
            tries_file.unlink(missing_ok=True)
            claimed.replace(stuck / claimed.name)
            return
        tries_file.write_text(json.dumps(tries), encoding="utf-8")
        claimed.replace(session / claimed.name)


def web_judge(config: Path, extract: WebExtractPolicy) -> NativeJudge:
    """The install's judge, allowed a whole capture as its input.

    Raises:
        SetupError: When the judge configuration cannot be read.
    """
    policy = judge_policy().model_copy(update={"max_input_bytes": extract.max_input_bytes})
    try:
        deployment = JudgeConfig.model_validate_json(config.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError("native judge configuration cannot be read or validated") from exc
    return NativeJudge(deployment, policy)


def add_web_extract(parser: argparse.ArgumentParser) -> None:
    """``anamnema web-extract --web-dir DIR --facts-dir DIR --judge-config FILE [--limit N]``."""
    parser.add_argument("--web-dir", type=Path, required=True)
    parser.add_argument("--facts-dir", type=Path, required=True)
    parser.add_argument("--judge-config", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=1)


def run_web_extract(args: argparse.Namespace) -> dict[str, Any]:
    """Extract up to ``--limit`` captures; the counts and each error, never a fact's text.

    Raises:
        SetupError: When a policy or the judge configuration cannot be read.
    """
    extract, prompt = web_extract_policy()
    extractor = WebExtractor(
        WebFolders(args.web_dir, args.facts_dir),
        (web_capture_policy(), extract, prompt),
        web_judge(args.judge_config, extract),
        speech_policy(),
        review_prompt=web_review_prompt(extract),
    )
    outcomes = extractor.run(args.limit)
    return {
        "extracted": sum(1 for o in outcomes if not o.error),
        "facts": sum(o.facts for o in outcomes),
        "failed": [{"capture": o.capture, "error": o.error} for o in outcomes if o.error],
        "waiting": len(extractor.waiting()),
    }
