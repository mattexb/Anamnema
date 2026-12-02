"""Small branches: stacked reminders, review pages, other hosts, launcher arguments, windows."""

import argparse

import pytest

from anamnema.entity_review import review_page
from anamnema.memhub_parsing import strip_host_wrappers
from anamnema.setup_config import SetupError, load_config
from anamnema.setup_plan import inspect_host
from anamnema.windows_cli import run_windows
from anamnema.worker_launcher import parse


@pytest.mark.parametrize(
    "value,expected",
    [
        ("words<system-reminder>a</system-reminder><system-reminder>b</system-reminder>", "words"),
        (
            "words<system-reminder>a</system-reminder>\n  <system-reminder>b</system-reminder>",
            "words",
        ),
        (
            "words<system-reminder>a</system-reminder>mid<system-reminder>b</system-reminder>",
            "words<system-reminder>a</system-reminder>mid",
        ),
    ],
)
def test_reminders_at_the_end_are_dropped_and_words_between_them_are_kept(value, expected):
    assert strip_host_wrappers(value) == expected


def test_a_review_page_with_only_proposed_entities_has_no_ambiguity_section():
    page = review_page(
        {
            "ambiguous": [],
            "unconfirmed": [{"name": "Office NAS", "type": "machine", "notes": 2}],
            "moves": [],
        }
    )
    assert "Names that fit several entities" not in page
    assert "- Office NAS (machine), 2 notes" in page


def test_a_host_that_is_not_linux_reports_no_distribution(monkeypatch):
    monkeypatch.setattr("anamnema.setup_plan.platform.system", lambda: "Darwin")
    host = inspect_host(load_config())
    assert host.system == "Darwin"
    assert host.distribution == "unknown"


def test_the_launcher_takes_the_worker_command_with_or_without_the_separator():
    base = ["--record", "/var/lib/fixture/record.json", "--parent-pid", "5", "--parent-start", "9"]
    assert parse([*base, "--", "/bin/sleep", "1"]).command == ["/bin/sleep", "1"]
    assert parse([*base, "/bin/sleep", "1"]).command == ["/bin/sleep", "1"]


@pytest.mark.parametrize("span,around", [(1, None), (-1, "window-key")])
def test_a_span_needs_a_window_to_center_on_and_is_never_negative(span, around):
    args = argparse.Namespace(span=span, around=around)
    with pytest.raises(SetupError, match="--span needs --around and is never negative"):
        run_windows(args)
