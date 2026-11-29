"""The subject question at a prompt (memory plan step 8).

Ported from the source project (7b8d1c9, alignment feature 12, 2026-11-28): ``Hooks._reminder`` and the
message count of ``Hooks.prompt``. At the first owner message of a session or of a context window
(a compaction resets the count), and every ``reminder_every`` messages after it, one line asks
whether the subject is the same, narrower or new, naming the briefings held; "same" costs
nothing, narrower or new is one ``brief-ask`` call. Each reminder shown is logged as an exposure
with the message it came at.
"""

from pathlib import Path

from anamnema.briefing_files import BriefFiles, brief_file_policy
from anamnema.briefing_stack import stack_policy
from anamnema.hook_session import count_message
from anamnema.subject_log import EXPOSURE, Held, held_in, held_line, log, log_path, subject_policy


def subject_reminder(
    path: Path, session: str, instance: str, roots: tuple[Path | None, Path | None]
) -> str | None:
    """Count this owner message and, when the question is due, return it (logged).

    ``roots`` are the briefing and stack roots the session's briefings are held under; without
    them the question names no briefing."""
    policy = subject_policy()
    message = count_message(path)
    if message < 1 or (message - 1) % policy.reminder_every:
        return None
    briefing_root, stack_root = roots
    held: list[Held] = []
    if briefing_root is not None and stack_root is not None:
        files = BriefFiles(briefing_root, brief_file_policy())
        held = held_in(stack_root, stack_policy(), files, instance, session)
    log(log_path(path.parent, session), EXPOSURE, message, held=[e.name for e in held])
    return policy.reminder.format(held=held_line(held), session=session, instance=instance)
