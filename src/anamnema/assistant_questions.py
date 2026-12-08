"""The setup questions about the assistant itself, saved as the user's settings.

They are asked by the wizard after the service questions and written to the settings folder only
when the answers are saved: the names the memory gives the owner and the assistant in every note,
how much context the assistant's model holds, which every briefing limit is a share of, and
whether a long test run started in the foreground gets a warning (Claude Code blocks the chat
until a foreground command ends).
"""

import json
from typing import Any

from anamnema import settings_files
from anamnema.setup_wizard import Questions

# The answer and the context it stands for, in tokens.
CONTEXT_WINDOWS = {"200k": 200000, "1m": 1000000}


def ask(questions: Questions) -> dict[str, dict[str, Any]]:
    """The settings the answers change, per settings file; nothing is written here."""
    names = json.loads(settings_files.text("notes.json"))["names"]
    owner = questions.text("The name the memory gives you, the owner", names["owner"])
    agent = questions.text("The name the memory gives your assistant", names["agent"])
    briefing = json.loads(settings_files.text("briefing.json"))
    current = next(
        (name for name, size in CONTEXT_WINDOWS.items() if size == briefing["context_tokens"]),
        "200k",
    )
    window = questions.choice(
        "How much context does the assistant's model hold, in tokens?",
        tuple(CONTEXT_WINDOWS),
        current,
    )
    gate = json.loads(settings_files.text("action_hook.json"))["foreground_gate"]
    warn = questions.yes(
        "Warn when a long test run is started in the foreground (it blocks the chat)?",
        bool(gate["enabled"]),
    )
    return {
        "notes.json": {"names": {"owner": owner, "agent": agent}},
        "briefing.json": {"context_tokens": CONTEXT_WINDOWS[window]},
        "action_hook.json": {"foreground_gate": {"enabled": warn}},
    }


def save(answers: dict[str, dict[str, Any]]) -> None:
    """Write each answer over the user's existing edits of its file."""
    for name, change in answers.items():
        settings_files.save(name, settings_files.merged(settings_files.changes(name) or {}, change))
