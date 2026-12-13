"""The model steps of a stored advice entry, run in the background.

A ``remember`` of advice (a failure, principle or rule) stores its note at once, then links it to
its activities and places it in a lesson on the service's models, which takes from seconds to a
minute. The command that stored the note starts itself again detached, with the request's id and
``--finish``: the service answers the stored note again and the detached run does the two steps,
each under its own id drawn from the request's, so running them twice changes nothing. Its answer
goes to a private log under the user's state home (XDG), newest ``KEPT`` kept.
"""

import os
import subprocess
import sys
from pathlib import Path

from anamnema import process_start
from anamnema.local_journal import journal_root

KEPT = 50


def log_folder() -> Path:
    """The folder of the background runs' logs, beside the local journal."""
    return journal_root(None).parent / "remember"


def start(request: str) -> dict[str, str]:
    """Start this same command again detached, finishing ``request`` (the arguments it was
    started with, then the request id and ``--finish``), and say where its answer goes; a run
    that cannot start says how to finish by hand, and the stored note stays either way."""
    folder = log_folder()
    finish = f"the same command with --request-id {request} --finish"
    command = [sys.executable, "-m", "anamnema", *sys.argv[1:], "--request-id", request, "--finish"]
    try:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        # The newest KEPT - 1 stay, so the log about to be written makes KEPT.
        logs = sorted(folder.glob("*.log"), key=lambda path: path.stat().st_mtime, reverse=True)
        for old in logs[KEPT - 1 :]:
            old.unlink(missing_ok=True)
        log = folder / f"{request}.log"
        descriptor = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "wb") as out:
            process_start.start(
                command, stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True
            )
    except OSError as exc:
        return {"state": "not_started", "why": str(exc), "next": f"run {finish}"}
    return {"state": "running in the background", "log": str(log), "again": f"run {finish}"}
