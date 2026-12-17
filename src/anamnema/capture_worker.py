"""Bounded foreground queue execution; scheduling never implies successful capture."""

import json
import sys
import time
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from anamnema.archive_models import digest
from anamnema.capture_cli import CaptureInput
from anamnema.capture_events import configuration_digest, expectations_present, prepare_job
from anamnema.capture_queue import CaptureFailure, CaptureJob, CaptureQueue
from anamnema.capture_queue_config import CaptureDeployment, CaptureQueuePolicy
from anamnema.native_judge import SAFE_NAME, SAFE_PATH, SAFE_REQUEST, first_rejection
from anamnema.setup_config import SetupError
from anamnema.snapshot_worker import run_command, run_worker


class CapturePending(SetupError):
    """An actionable bounded failure retains the exact queued request for retry."""

    category: CaptureFailure

    def __init__(self, category: CaptureFailure) -> None:
        self.category = category
        super().__init__(f"capture request remains pending ({category})")


class CaptureChildReport(BaseModel):
    """Validate only the child's count/proof contract; never retain surplus output fields."""

    model_config = ConfigDict(strict=True, extra="ignore")
    mode: Literal["apply"]
    marks: int = Field(ge=0)
    notes_model_calls: int = Field(ge=0, le=0)
    source_marks_digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    sources_verified: bool
    inserted: int = Field(default=0, ge=0)
    already_present: int = Field(default=0, ge=0)
    not_materialized: int = Field(default=0, ge=0)
    placed_again: int = Field(default=0, ge=0)
    topics_created: int = Field(default=0, ge=0)
    topic_joins: int = Field(default=0, ge=0)
    lesson_notes: tuple[str, ...] = ()


class LessonChainReport(BaseModel):
    """What is kept from the lesson step after a capture: counts only, never lesson text."""

    model_config = ConfigDict(strict=True, extra="ignore")
    status: Literal["success"]
    lessons: list[JsonValue]
    unresolved: list[JsonValue]
    already_judged: list[JsonValue] = []
    judge_again: list[JsonValue] = []
    refused: list[JsonValue] = []
    held_back: list[JsonValue] = []


# The failure classes a lesson-chain report may name; any other is reported as "other".
KNOWN_FAILURES = frozenset(
    {
        "JudgePromptError",
        "JudgeWorkerError",
        "JudgeEnvelopeError",
        "JudgeAnswerError",
        "SetupError",
        "StoreUnavailable",
        "MemoryConflict",
        "RequestInProgress",
        "ReceiptUnknown",
        "ValidationError",
        "OSError",
        "TimeoutError",
        "Unresolved",
        "NoRecord",
        "Refused",
        "NotSent",
    }
)
# A step sent and not answered: the service may still finish it, so it is looked up, never
# called failed.
UNANSWERED = frozenset({"Unresolved", "NoRecord"})


class StepFailed(SetupError):
    """A lesson-chain child that exited with an error; ``details`` is what may be reported."""

    def __init__(self, context: str, code: int, details: dict[str, JsonValue]) -> None:
        super().__init__(f"{context} exited {code}")
        self.details: dict[str, JsonValue] = {"exit": code, **details}


class LinkApplyReport(BaseModel):
    """The typed answer of ``link-concepts --apply``: anything else is not a finished link."""

    model_config = ConfigDict(strict=True, extra="ignore")
    status: Literal["complete", "partial"]
    mode: Literal["apply"]
    notes: int = Field(ge=0)
    calls: list[dict[str, JsonValue]]


def _safe(details: object) -> dict[str, JsonValue]:
    """A failure's reportable form, checked again here: a known class name, whole numbers under
    plain names, a schema path. Anything else is dropped; an unknown class becomes "other"."""
    found = cast(dict[object, object], details) if isinstance(details, dict) else {}
    kind = found.get("kind")
    known = isinstance(kind, str) and kind in KNOWN_FAILURES
    safe: dict[str, JsonValue] = {"kind": kind if known and isinstance(kind, str) else "other"}
    for key, value in found.items():
        if key in ("kind", "at"):
            continue
        if type(value) is int and SAFE_NAME.fullmatch(str(key)):
            safe[str(key)] = value
    at = found.get("at")
    if isinstance(at, str) and SAFE_PATH.fullmatch(at):
        safe["at"] = at
    request = found.get("request")
    if isinstance(request, str) and SAFE_REQUEST.fullmatch(request):
        safe["request"] = request
    return safe


def _step(
    command: list[str], deployment: CaptureDeployment, bounds: CaptureQueuePolicy, context: str
) -> str:
    """Run one lesson-chain child and return its output.

    A child that fails names the failure on its error line (``{"error": ..., "details": ...}``);
    only the details pass, checked by ``_safe``: the message is never copied, since it may quote
    input.

    Raises:
        StepFailed: When the child exits with an error.
    """
    result = run_command(command, deployment, bounds, context)
    if result.code == 0:
        return result.stdout.decode("utf-8", errors="replace").strip()
    details: dict[str, JsonValue] = {"kind": "other"}
    for line in reversed(result.stderr.decode("utf-8", errors="replace").splitlines()):
        try:
            found: JsonValue = json.loads(line)
        except ValueError:
            continue
        if isinstance(found, dict) and "error" in found:
            details = _safe(found.get("details"))
            break
    raise StepFailed(context, result.code, details)


class StepUnresolved(StepFailed):
    """A lesson-chain step the service did not answer in time, still unknown when the chain's
    time ran out: ``details["request"]`` is the id to look it up or finish it under."""


def _settled(
    command: list[str],
    deployment: CaptureDeployment,
    policy: CaptureQueuePolicy,
    context: str,
    deadline: float,
) -> str:
    """One lesson-chain step to its answer. A step sent and not answered is looked up under its
    request id, every ``retry_seconds``, until the service has stored it or ``deadline`` passes;
    a lookup never applies anything.

    Raises:
        StepFailed: When the step failed.
        StepUnresolved: When it was still unanswered at ``deadline``, or a lookup was refused:
            the write's outcome stays unknown.
    """
    bounds = policy.model_copy(update={"job_timeout_seconds": deadline - time.monotonic()})
    try:
        return _step(command, deployment, bounds, context)
    except StepFailed as exc:
        request = exc.details.get("request")
        if exc.details.get("kind") not in UNANSWERED or not isinstance(request, str):
            raise
        unanswered = exc
    while (left := deadline - time.monotonic()) > 0:
        time.sleep(min(policy.retry_seconds, left))
        left = deadline - time.monotonic()
        if left <= 0:
            break
        bounds = policy.model_copy(update={"job_timeout_seconds": left})
        try:
            output = _step([*command, "--request-id", request], deployment, bounds, context)
        except StepFailed as exc:
            if exc.details.get("kind") in UNANSWERED:
                continue
            # A refused lookup proves nothing about the write it asks after: the step stays
            # unresolved under its own request id, and no lookup or send follows.
            details = {**unanswered.details, "lookup": exc.details.get("kind", "other")}
            raise StepUnresolved(context, cast(int, unanswered.details["exit"]), details) from exc
        try:
            looked: JsonValue = json.loads(output)
        except ValueError:
            continue
        if isinstance(looked, dict) and looked.get("state") == "stored":
            return json.dumps(looked.get("result"))
    raise StepUnresolved(context, cast(int, unanswered.details["exit"]), unanswered.details)


def _link_outcome(output: str) -> dict[str, JsonValue]:
    """The link step as its typed answer says: done when complete, partial with the failed
    calls' count and first safe reason, unknown when the answer is not the typed report."""
    try:
        report = LinkApplyReport.model_validate_json(output)
    except ValidationError:
        return {"link": "unknown"}
    if report.status == "complete":
        return {"link": "done"}
    failed = [call for call in report.calls if "error" in call or "error_details" in call]
    outcome: dict[str, JsonValue] = {"link": "partial", "link_failed_calls": len(failed)}
    if failed:
        outcome["link_reason"] = _safe(failed[0].get("error_details"))
    return outcome


def _reason(exc: Exception) -> dict[str, JsonValue]:
    """Why a step failed, in its reportable form; never an error message or a value."""
    if isinstance(exc, StepFailed):
        return exc.details
    if isinstance(exc, ValidationError):
        return _safe({"kind": "ValidationError", "at": first_rejection(exc)})
    return _safe({"kind": "OSError" if isinstance(exc, OSError) else type(exc).__name__})


def _lesson_command(
    notes: tuple[str, ...],
    deployment: CaptureDeployment,
    verb: str = "build-lessons",
) -> list[str]:
    """``build-lessons`` (or ``link-concepts``) for the capture's own advice notes, with the
    capture's own files; both run on the memory service's own models."""
    command = [
        sys.executable,
        "-m",
        "anamnema",
        verb,
        "--instance",
        deployment.instance,
        "--config",
        str(deployment.config),
    ]
    if verb == "link-concepts":
        return [*command, *_files(deployment), "--apply", "--notes", *notes]
    return [*command, *_files(deployment), *(a for n in notes for a in ("--note", n))]


def _files(deployment: CaptureDeployment) -> list[str]:
    """The deployment's configuration files, as the capture child gets them."""
    command: list[str] = []
    for field in (
        "archive_config",
        "memory_config",
        "search_config",
        "speech_config",
        "extraction_config",
        "lessons_config",
        "service_config",
    ):
        value = getattr(deployment, field)
        if value is not None:
            command.extend(["--" + field.replace("_", "-"), str(value)])
    return command


def chain_lessons(
    notes: tuple[str, ...],
    deployment: CaptureDeployment,
    policy: CaptureQueuePolicy,
    deadline: float,
) -> dict[str, JsonValue]:
    """Link a capture's own advice notes to their activities, then judge them into lessons.

    The capture is already complete: a step that cannot run, times out or fails leaves the
    notes pending for the finishing chain and is reported, never turned into a capture failure.
    The report keeps each step apart: whether the link ran and how many calls failed, whether
    the lesson job ran, and what it decided: lessons written, notes left unresolved, notes it
    found already judged, notes to judge again, notes held back. Which lesson a note belongs to
    is not in it: membership is read from the memory, never inferred from these counts.
    """
    report: dict[str, JsonValue] = {"notes": len(notes)}
    if not notes:
        return {
            **report,
            "link": "skipped",
            "build": "skipped",
            "reason": "no advice note owed a lesson",
        }
    if deployment.service_config is None:
        return {
            **report,
            "link": "skipped",
            "build": "skipped",
            "reason": "no memory service deployed",
        }
    remaining = min(policy.lesson_chain_seconds, deadline - time.monotonic())
    if remaining <= 0:
        return {
            **report,
            "link": "skipped",
            "build": "skipped",
            "reason": "worker deadline reached",
        }
    until = time.monotonic() + remaining
    # The notes are linked to their activities first, then judged; a link step that cannot run
    # leaves them owed a link, and the lesson job still runs.
    try:
        output = _settled(
            _lesson_command(notes, deployment, "link-concepts"),
            deployment,
            policy,
            "link step",
            until,
        )
    except StepUnresolved as exc:
        report |= {"link": "unresolved", "link_reason": _reason(exc)}
    except (OSError, ValueError) as exc:
        report |= {"link": "failed", "link_reason": _reason(exc)}
    else:
        report |= _link_outcome(output)
    if until - time.monotonic() <= 0:
        return {**report, "build": "skipped", "reason": "no time left"}
    try:
        output = _settled(
            _lesson_command(notes, deployment), deployment, policy, "lesson step", until
        )
    except StepUnresolved as exc:
        return {**report, "build": "unresolved", "reason": _reason(exc)}
    except (OSError, ValueError) as exc:
        return {**report, "build": "failed", "reason": _reason(exc)}
    try:
        built = LessonChainReport.model_validate_json(output)
    except ValidationError as exc:
        return {**report, "build": "unknown", "reason": _reason(exc)}
    return {
        **report,
        "build": "done",
        "lessons_written": len(built.lessons),
        "unresolved": len(built.unresolved),
        "already_judged": len(built.already_judged),
        "judge_again": len(built.judge_again),
        "refused": len(built.refused),
        "held_back": len(built.held_back),
        "membership": "not read here",
    }


def _ready(
    job: CaptureJob, deployment: CaptureDeployment, policy: CaptureQueuePolicy, deadline: float
) -> CaptureInput:
    until = min(deadline, time.monotonic() + policy.wait_seconds)
    category: CaptureFailure = "unflushed"
    while True:
        if configuration_digest(deployment, policy) != job.config_digest:
            raise CapturePending("configuration_changed")
        try:
            prepared = prepare_job(job, deployment)
            if expectations_present(job, prepared):
                return prepared
            category = "unflushed"
        except OSError, ValueError:
            category = "invalid_transcript"
        remaining = until - time.monotonic()
        if remaining <= 0:
            raise CapturePending(category)
        time.sleep(min(policy.poll_seconds, remaining))


def _command(job: CaptureJob, deployment: CaptureDeployment) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "anamnema",
        "capture",
        "--apply",
        "--instance",
        deployment.instance,
        "--file",
        str(job.transcript),
        "--session",
        job.session,
        "--config",
        str(deployment.config),
    ]
    command.extend(["--selection", job.selection.model_dump_json()])
    command.extend(["--journal-dir", str(deployment.state_root / "journal")])
    if job.attempts:
        # A retry looks every part up first, finishes an accepted one and sends the rest.
        command.append("--finish")
    for field in (
        "archive_config",
        "memory_config",
        "search_config",
        "speech_config",
        "capture_config",
        "growth_judge_config",
        "growth_config",
        "cards_config",
        "service_config",
    ):
        value = getattr(deployment, field)
        if value is not None:
            command.extend(["--" + field.replace("_", "-"), str(value)])
    return command


def execute_job(
    job: CaptureJob, deployment: CaptureDeployment, policy: CaptureQueuePolicy, deadline: float
) -> dict[str, JsonValue]:
    """Use a bounded installed CLI child; never count a changed source selection as complete."""
    prepared = _ready(job, deployment, policy, deadline)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise CapturePending("deadline")
    bounds = policy.model_copy(
        update={"job_timeout_seconds": min(policy.job_timeout_seconds, remaining)}
    )
    try:
        output = run_worker(_command(job, deployment), deployment, bounds, "capture worker")
        result = CaptureChildReport.model_validate_json(output)
    except (OSError, ValueError) as exc:
        raise CapturePending("capture_failed") from exc
    if configuration_digest(deployment, policy) != job.config_digest:
        raise CapturePending("configuration_changed")
    if (
        result.source_marks_digest != digest([mark.id for mark in prepared.marks])
        or result.marks != len(prepared.marks)
        or prepared.marks
        and result.sources_verified is not True
    ):
        raise CapturePending("capture_failed")
    done: dict[str, JsonValue] = result.model_dump(
        mode="json", exclude={"mode", "sources_verified", "lesson_notes"}
    )
    done["lesson_step"] = chain_lessons(result.lesson_notes, deployment, policy, deadline)
    return done


def drain_capture(
    queue: CaptureQueue, *, deadline: float | None = None, seen: set[str] | None = None
) -> dict[str, Any]:
    """One foreground worker skips failed jobs for this pass instead of poisoning later work."""
    done, failed = 0, 0
    attempted: set[str] = set() if seen is None else seen
    deadline = min(
        deadline if deadline is not None else float("inf"),
        time.monotonic() + queue.policy.max_worker_seconds,
    )
    with queue.worker():
        while time.monotonic() < deadline:
            pending = [
                job
                for job in queue.inspect().pending
                if job.id not in attempted and job.not_before <= time.time()
            ]
            if not pending:
                break
            job = pending[0]
            attempted.add(job.id)
            try:
                result = execute_job(job, queue.deployment, queue.policy, deadline)
            except CapturePending as exc:
                queue.failed(job, exc.category)
                failed += 1
            else:
                queue.complete(job, result)
                done += 1
    return {
        "completed": done,
        "failed": failed,
        "pending": len(queue.inspect().pending),
        "worker_budget_exhausted": time.monotonic() >= deadline,
    }
