"""The setup questions about the assistant: asked, then saved over the user's other edits."""

import io
import json

import pytest

from anamnema import assistant_questions, settings_files
from anamnema.setup_wizard import Questions, WizardCancelled


def _questions(answers: str) -> Questions:
    return Questions(io.StringIO(answers), io.StringIO())


def test_blank_answers_keep_the_defaults():
    answers = assistant_questions.ask(_questions("\n\n\n\n"))
    assert answers == {
        "notes.json": {"names": {"owner": "Owner", "agent": "Assistant"}},
        "briefing.json": {"context_tokens": 200000},
        "action_hook.json": {"foreground_gate": {"enabled": True}},
    }


def test_the_answers_are_saved_over_the_other_edits():
    settings_files.save("action_hook.json", {"retry_seconds": 12})
    answers = assistant_questions.ask(_questions("Robin\nKestrel\n1m\nno\n"))
    assistant_questions.save(answers)
    hook = json.loads(settings_files.text("action_hook.json"))
    assert hook["retry_seconds"] == 12
    assert hook["foreground_gate"]["enabled"] is False
    assert hook["foreground_gate"]["extra"]
    assert json.loads(settings_files.text("briefing.json"))["context_tokens"] == 1000000
    names = json.loads(settings_files.text("notes.json"))["names"]
    assert names == {"owner": "Robin", "agent": "Kestrel"}


def test_a_saved_window_is_offered_again():
    settings_files.save("briefing.json", {"context_tokens": 1000000})
    output = io.StringIO()
    assistant_questions.ask(Questions(io.StringIO("\n\n\n\n"), output))
    assert "(200k/1m) [1m]" in output.getvalue()


def test_ended_input_saves_nothing():
    with pytest.raises(WizardCancelled):
        assistant_questions.ask(_questions("Robin\n"))
    assert settings_files.source("notes.json") is None
