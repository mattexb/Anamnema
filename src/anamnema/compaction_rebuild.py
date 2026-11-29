"""The rebuild of a session's held briefings across a compaction (memory plan step 10).

Ported from the source project (7b8d1c9, alignment feature 12, 2026-11-28): ``rebuild.py`` ``begin``,
``lines`` and ``_kept``, and ``start_rebuild`` and ``run_rebuild`` of ``cli/briefings.py``. At
the compaction's SessionStart the window hook records the held set under a generation named by
the transcript's size, so a second start for the same compaction starts nothing, marks an
earlier rebuild of the session still running as replaced, and launches the rebuild detached. The
job rebuilds the held briefings by groups (``compaction_merge``), under the finishing chain's
lock. Until it ends the session is told the old briefings are pending; a failed rebuild is said
once and leaves them as they were; a finished one names those it left unchanged or behind.
"""

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from pydantic import ValidationError

from anamnema.archive_models import digest
from anamnema.briefing_change import rebuild_policy
from anamnema.briefing_stack import StackState, stack_policy
from anamnema.private_files import PrivateFiles

if TYPE_CHECKING:
    from anamnema.nightly import NightlyConfig

RUNNING, DONE, FAILED, REPLACED = "running", "done", "failed", "replaced"
FILES = PrivateFiles(0o700, 0o600, ".rebuild-")


def records(state_directory: Path) -> Path:
    """Where the compaction rebuilds are recorded, beside the finishing chain's runs."""
    return state_directory / "rebuilds"


def record_path(state_directory: Path, instance: str, session: str, generation: str) -> Path:
    return records(state_directory) / f"{digest([instance, session])}.{generation}.json"


def generation_of(transcript: Path) -> str:
    """The compaction's name: the transcript's size at its SessionStart; a later compaction sees
    a longer transcript."""
    return str(transcript.stat().st_size)


def session_bundles(stack_root: Path, instance: str, session: str) -> list[str]:
    """The bundles the session holds and has not dropped, read without the stack's lock."""
    path = stack_root / digest([instance, session]) / stack_policy().state_file
    try:
        state = StackState.model_validate_json(path.read_text(encoding="utf-8"))
    except OSError, UnicodeError, ValidationError:
        return []
    return sorted({item.briefing for item in state.held.values() if not item.dropped})


def read_record(path: Path) -> dict[str, Any]:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return {}
    return cast(dict[str, Any], found) if isinstance(found, dict) else {}


def update(path: Path, **fields: Any) -> dict[str, Any]:
    record = {**read_record(path), **fields}
    FILES.save(path, json.dumps(record, indent=2, ensure_ascii=False).encode("utf-8"))
    return record


def begin(config: NightlyConfig, session: str, generation: str) -> dict[str, Any] | None:
    """Record a rebuild for this compaction; None when the session holds no briefing, there is
    no briefing stage, or this compaction's rebuild was already recorded."""
    if config.briefings is None:
        return None
    members = session_bundles(config.briefings.stack_root, config.instance, session)
    if not members:
        return None
    path = record_path(config.state_directory, config.instance, session, generation)
    if path.exists():
        return None
    FILES.directory(config.state_directory)
    FILES.directory(records(config.state_directory))
    prefix = digest([config.instance, session])
    for older in records(config.state_directory).glob(f"{prefix}.*.json"):
        if read_record(older).get("status") == RUNNING:
            update(older, status=REPLACED, replaced_by=generation)
    return update(
        path,
        generation=generation,
        session=session,
        started=datetime.now(UTC).isoformat(),
        status=RUNNING,
        members=members,
    )


def start(config_path: Path, session: str, transcript: Path) -> bool:
    """At a compaction: record and launch the session's rebuild, detached; False when there is
    nothing to rebuild."""
    # The nightly chain loads the store driver; only a compaction start needs its config.
    from anamnema.nightly import nightly_config

    config = nightly_config(config_path)
    generation = generation_of(transcript)
    if begin(config, session, generation) is None:
        return False
    path = record_path(config.state_directory, config.instance, session, generation)
    command = [str(config.executable), "rebuild-session", "--nightly-config", str(config_path)]
    command += ["--session", session, "--generation", generation, *config.common]
    with path.with_suffix(".log").open("wb") as out:
        os.chmod(out.name, 0o600)
        job = subprocess.Popen(  # noqa: S603 - fixed argument list, no shell
            command, stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True
        )
    update(path, pid=job.pid)
    return True


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lines(state_directory: Path, instance: str, session: str) -> list[str]:
    """What the session is told about its rebuilds, each state once: a running one makes the
    old briefings pending, a failed one says why and keeps them, a finished one names those it
    left unchanged. A running record whose job is gone is recorded as failed."""
    policy = rebuild_policy()
    said_path = records(state_directory) / f"{digest([instance, session])}.said"
    try:
        said = set(said_path.read_text(encoding="utf-8").split())
    except OSError:
        said = set[str]()
    told: list[str] = []
    prefix = digest([instance, session])
    for path in sorted(records(state_directory).glob(f"{prefix}.*.json")):
        record = read_record(path)
        status = record.get("status")
        if status == RUNNING and record.get("pid") and not _alive(int(record["pid"])):
            record = update(path, status=FAILED, error="the rebuild job ended before finishing")
            status = FAILED
        key = f"{record.get('generation')}:{status}"
        members = ", ".join(record.get("members") or [])
        if key in said or status not in (RUNNING, FAILED, DONE):
            continue
        if status == RUNNING:
            told.append(policy.pending.format(members=members))
        elif status == FAILED:
            told.append(
                policy.failed.format(reason=record.get("error") or "unknown", members=members)
            )
        elif record.get("unchanged"):
            told.append(policy.unchanged.format(members=", ".join(record["unchanged"])))
        said.add(key)
    if told:
        FILES.save(said_path, "\n".join(sorted(said)).encode("utf-8"))
    return told
