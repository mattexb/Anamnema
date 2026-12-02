"""The loop check's start at a compaction, detached (the source project ``cli/hook_events.py``).

Kept apart from ``loop_cli`` so the window hook, which never loads the store driver, can start
the check of the window a compaction closed.
"""

import os
import subprocess
import sys
from pathlib import Path

from anamnema import process_start
from anamnema.recall_hook import RecallDeployment


def start_loop_check(
    deployment: RecallDeployment, deployment_file: Path, session: str, transcript: Path
) -> bool:
    """At a compaction: check the window it closes, detached; False without a reports folder."""
    if deployment.loop_reports is None:
        return False
    command = [sys.executable, "-m", "anamnema", "loop-check", "--instance", deployment.instance]
    command += ["--config", str(deployment.config)]
    if deployment.archive_config is not None:
        command += ["--archive-config", str(deployment.archive_config)]
    # The store's own labels and bounds, never the packaged ones: RecallDeployment refuses
    # loop_reports without memory_config, so a deployment that starts the loop always has one.
    command += ["--memory-config", str(deployment.memory_config)]
    command += ["--deployment", str(deployment_file), "--reports", str(deployment.loop_reports)]
    command += ["--session", session, "--transcript", str(transcript)]
    # A failed check leaves its output in a private log beside the reports.
    deployment.loop_reports.mkdir(parents=True, exist_ok=True, mode=0o700)
    log = deployment.loop_reports / f"{session}.loop-check.log"
    descriptor = os.open(log, os.O_WRONLY | os.O_TRUNC | os.O_CREAT, 0o600)
    with os.fdopen(descriptor, "wb") as out:
        process_start.start(
            command, stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True
        )
    return True
