"""The single Anamnema command; setup currently offers read-only planning."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from importlib import metadata
from importlib.resources import files
from pathlib import Path
from typing import Any

from anamnema import assistant_questions
from anamnema.action_hook import add_action_hook, run_action_hook
from anamnema.batch_cli import add_window_batch, run_window_batch
from anamnema.briefing_delivery_cli import add_briefing_delivery, run_briefing_delivery
from anamnema.briefing_refresh import add_briefing_refresh, run_briefing_refresh
from anamnema.capture_event_cli import add_capture_events, run_capture_events
from anamnema.compaction_rebuild_cli import run_rebuild_session
from anamnema.config_cli import add_config, run_config
from anamnema.continuity_cli import add_continuity, run_continuity
from anamnema.doctor import add_doctor, run_doctor
from anamnema.finishing import add_finishing, run_finishing
from anamnema.import_cli import run_import
from anamnema.install_cli import add_install, run_install
from anamnema.installed import complete
from anamnema.keyring_cli import add_keyring, run_keyring
from anamnema.memory_cli import COMMANDS, add_memory_commands, run_memory
from anamnema.native_judge import safe_details
from anamnema.notice_display import add_display_hook, coloured, run_display_hook
from anamnema.oddities import (
    add_oddities_arguments,
    add_oddity_arguments,
    run_oddities,
    run_oddity,
)
from anamnema.process_cli import run_process
from anamnema.recall_hook import add_recall_hook, run_recall_hook
from anamnema.remote_cli import add_link_entities, run_remote
from anamnema.result_hook import add_result_hook, run_result_hook
from anamnema.settings_page import add_settings, run_settings
from anamnema.setup_answers import save_answers
from anamnema.setup_config import SetupError, load_config
from anamnema.setup_plan import inspect_host, plan
from anamnema.setup_wizard import Questions, WizardCancelled, collect, review
from anamnema.turn_review import add_flag, add_review_hook, run_flag, run_review_hook
from anamnema.uninstall_cli import add_uninstall, run_uninstall
from anamnema.usage_cli import add_usage, hook_bound, run_usage, timed_hook
from anamnema.web_capture import (
    add_web_capture_hook,
    add_web_rescue,
    run_web_capture,
    run_web_rescue,
)
from anamnema.web_chain import (
    add_chain_arguments,
    add_web_run,
    chain_starter,
    run_web_kick,
    run_web_run,
)
from anamnema.web_extract import add_web_extract, run_web_extract
from anamnema.window_hook import add_window_hook, run_window_hook
from anamnema.windows_cli import add_windows, run_windows


def _parser() -> argparse.ArgumentParser:
    """Declare the single command surface independently of execution."""
    parser = argparse.ArgumentParser(prog="anamnema")
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {metadata.version('anamnema')}"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    add_window_batch(
        commands.add_parser("batch-window", help="prepare or run archive/extraction/storage jobs")
    )
    add_briefing_delivery(
        commands.add_parser("briefing", help="inspect or deliver immutable recall pages")
    )
    add_keyring(
        commands.add_parser("keyring", help="store or verify credentials without printing values")
    )
    add_capture_events(
        commands.add_parser("capture-events", help="queue native capture and run its worker")
    )
    add_continuity(
        commands.add_parser("continuity", help="explicit Claude read/snapshot lifecycle")
    )
    add_link_entities(
        commands.add_parser("link-entities", help="link due notes to entities; dry-run default")
    )
    add_finishing(commands.add_parser("finish", help="run the finishing pass after stored windows"))
    add_usage(commands.add_parser("usage", help="the day's hook runs, times and failures"))
    add_windows(
        commands.add_parser("windows", help="a session's closed windows, or those around one")
    )
    rebuild = commands.add_parser(
        "rebuild-session", help="rebuild a session's held briefings after a compaction"
    )
    add_finishing(rebuild)
    rebuild.add_argument("--session", required=True)
    rebuild.add_argument("--generation", required=True)
    add_install(
        commands.add_parser("install", help="plan or apply the native logged-in-user profile")
    )
    add_config(commands.add_parser("config", help="see, change or reset the settings in effect"))
    add_doctor(commands.add_parser("doctor", help="whether every part of the memory is healthy"))
    add_settings(commands.add_parser("settings", help="open the settings and Health page"))
    add_uninstall(
        commands.add_parser("uninstall", help="plan or remove everything the install put here")
    )
    add_recall_hook(
        commands.add_parser("recall-hook", help="UserPromptSubmit recall; native JSON on stdin")
    )
    add_action_hook(
        commands.add_parser("action-hook", help="PreToolUse lessons by fit; native JSON on stdin")
    )
    capture_parser = commands.add_parser(
        "web-capture", help="save a web search for memory; JSON on stdin"
    )
    add_web_capture_hook(capture_parser)
    add_chain_arguments(capture_parser)
    add_web_rescue(
        commands.add_parser("web-rescue", help="list failed web saves, or save a session's again")
    )
    add_web_run(commands.add_parser("web-run", help="extract and store waiting web searches"))
    add_web_run(
        commands.add_parser("web-kick", help="at session end, start a run if a search waits")
    )
    add_web_extract(commands.add_parser("web-extract", help="turn saved web searches into facts"))
    add_result_hook(
        commands.add_parser("result-hook", help="notes after a tool failure; JSON on stdin")
    )
    add_window_hook(
        commands.add_parser("window-hook", help="SessionStart after a compaction; JSON on stdin")
    )
    add_review_hook(
        commands.add_parser("review-hook", help="Stop: memory checks to settle; JSON on stdin")
    )
    add_display_hook(
        commands.add_parser(
            "display-hook", help="MessageDisplay: colour the memory's lines; JSON on stdin"
        )
    )
    add_flag(commands.add_parser("flag", help="queue a suspect note, or defer its check"))
    add_oddity_arguments(commands.add_parser("oddity", help="log one thing the memory did oddly"))
    add_oddities_arguments(
        commands.add_parser("oddities", help="count the logged oddities by kind and week")
    )
    add_briefing_refresh(
        commands.add_parser(
            "briefing-refresh", help="UserPromptSubmit rebuilt-briefing delivery; JSON on stdin"
        )
    )
    setup = commands.add_parser("setup", help="inspect prerequisites and plan native Debian setup")
    setup.add_argument("--config", type=Path, help="complete nonsecret setup JSON configuration")
    setup.add_argument("--backend", choices=("vulkan", "cpu", "cuda", "api"))
    setup.add_argument(
        "--save", type=Path, help="new nonsecret answer file; wizard confirmation required"
    )
    mode = setup.add_mutually_exclusive_group()
    mode.add_argument("--keyring-guide", action="store_true", help="read the packaged manual guide")
    mode.add_argument(
        "--wizard", action="store_true", help="collect and review nonsecret setup choices"
    )
    mode.add_argument("--dry-run", action="store_true", help="read-only planning (the default)")
    mode.add_argument(
        "--apply", action="store_true", help="refused: installing is `anamnema install`"
    )
    ingest = commands.add_parser("import", help="copy a Claude transcript without modifying it")
    ingest.add_argument("--file", type=Path, required=True)
    ingest.add_argument(
        "--instance", required=True, help="the assistant instance that owns this copy"
    )
    ingest.add_argument("--session", required=True, help="native session identity, not a file path")
    ingest.add_argument("--config", type=Path, help="project setup/keyring configuration")
    ingest.add_argument(
        "--archive-config", type=Path, help="complete nonsecret archive policy JSON"
    )
    ingest.add_argument(
        "--closed", action="store_true", help="explicitly attest the session is closed"
    )
    import_mode = ingest.add_mutually_exclusive_group()
    import_mode.add_argument(
        "--dry-run", action="store_true", help="parse/report only (the default)"
    )
    import_mode.add_argument(
        "--apply", action="store_true", help="archive and verify it through the memory service"
    )
    ingest.add_argument("--service-config", type=Path, help="the memory service to send to")
    ingest.add_argument(
        "--journal-dir",
        type=Path,
        help="where this machine keeps its submission journal (default: the user state folder)",
    )
    ingest.add_argument(
        "--finish",
        action="store_true",
        help="with --apply: look up every part sent before, finish the accepted ones and send "
        "the rest",
    )
    process = commands.add_parser(
        "process", help="prepare conversations or explicitly extract notes"
    )
    process.add_argument("--file", type=Path, required=True)
    process.add_argument("--instance", required=True, help="assistant instance owning the source")
    process.add_argument("--session", required=True, help="explicit native session identity")
    process.add_argument("--archive-config", type=Path, help="complete nonsecret archive policy")
    process.add_argument("--speech-config", type=Path, help="complete nonsecret speech policy")
    process.add_argument(
        "--notes-config", type=Path, help="complete nonsecret chunk/request policy"
    )
    process.add_argument("--closed", action="store_true", help="attest the session has ended")
    process.add_argument("--config", type=Path, help="complete nonsecret local setup configuration")
    process.add_argument(
        "--extraction-config", type=Path, help="complete execution/collection policy"
    )
    process.add_argument(
        "--model-file", type=Path, help="explicit local model file for verified apply"
    )
    processing_mode = process.add_mutually_exclusive_group()
    processing_mode.add_argument(
        "--dry-run", action="store_true", help="read-only preview (default)"
    )
    processing_mode.add_argument(
        "--apply", action="store_true", help="verify archive, extract and save notes"
    )
    process.add_argument("--service-config", type=Path, help="the memory service to send to")
    process.add_argument(
        "--journal-dir",
        type=Path,
        help="where this machine keeps its submission journal (default: the user state folder)",
    )
    process.add_argument(
        "--finish",
        action="store_true",
        help="with --apply: look up every part sent before, finish the accepted ones and send "
        "the rest",
    )
    add_memory_commands(commands)
    return parser


type _Outcome = tuple[Any, int | None, int]
"""What a command prints, the JSON indent it prints with, and its exit status."""

_HOOKS: dict[str, tuple[str, Callable[..., Any]]] = {
    "recall-hook": ("prompt", run_recall_hook),
    "action-hook": ("pre-tool", run_action_hook),
    "result-hook": ("post-tool", run_result_hook),
    "window-hook": ("session-start", run_window_hook),
    "review-hook": ("stop", run_review_hook),
}
"""Each hook command's native event and runner."""


def _run_hook(args: argparse.Namespace) -> _Outcome:
    event, runner = _HOOKS[args.command]
    return timed_hook(args, event, runner, sys.stdin, hook_bound(args)), None, 0


# The commands whose partial outcome is not success: something they were asked is not done.
PARTIAL_EXITS_TWO = frozenset(
    {"brief", "name-notes", "link-concepts", "capture", "store", "web-store"}
)


def _run_memory_command(args: argparse.Namespace) -> _Outcome:
    result = run_memory(args)
    unfinished = result.get("status") in {"failed", "partial"}
    return (
        result,
        2,
        2 if args.command in PARTIAL_EXITS_TWO and unfinished else 0,
    )


def _partial(result: dict[str, Any]) -> _Outcome:
    """A run that kept some of its work held exits 2."""
    return result, 2, 2 if result.get("status") == "partial" else 0


def _failed(result: dict[str, Any], key: str = "failed") -> int:
    return 2 if result.get(key) else 0


def _capture_events(args: argparse.Namespace) -> _Outcome:
    result = run_capture_events(args, sys.stdin)
    return result, None, _failed(result)


def _web_extract(args: argparse.Namespace) -> _Outcome:
    result = run_web_extract(args)
    return result, 2, _failed(result)


def _finishing(args: argparse.Namespace) -> _Outcome:
    record = run_finishing(args)
    return record, 2, _failed(record)


# Every command but the hooks, the memory commands and setup: what it prints, with its indent.
# Grouped as the help lists them: batches and captures, web, finishing, reports, install.
def _doctor(args: argparse.Namespace) -> _Outcome:
    report = run_doctor(args)
    return report, 2, 0 if report["healthy"] else 2


_ROUTES: dict[str, Callable[[argparse.Namespace], _Outcome]] = {
    "batch-window": lambda a: (run_window_batch(a), 2, 0),
    "briefing": lambda a: (run_briefing_delivery(a), 2, 0),
    "keyring": lambda a: (run_keyring(a, sys.stdin), None, 0),
    "capture-events": _capture_events,
    "continuity": lambda a: (run_continuity(a, sys.stdin), None, 0),
    "web-capture": lambda a: (run_web_capture(a, sys.stdin, chain_starter(a)), None, 0),
    "web-rescue": lambda a: (run_web_rescue(a), 2, 0),
    "web-run": lambda a: (run_web_run(a), 2, 0),
    "web-kick": lambda a: (run_web_kick(a), None, 0),
    "web-extract": _web_extract,
    "link-entities": lambda a: (run_remote(a), 2, 0),
    "rebuild-session": lambda a: (run_rebuild_session(a), 2, 0),
    "finish": _finishing,
    "usage": lambda a: (run_usage(a), 2, 0),
    "windows": lambda a: (run_windows(a), 2, 0),
    "flag": lambda a: (run_flag(a), None, 0),
    "oddity": lambda a: (run_oddity(a), None, 0),
    "oddities": lambda a: (run_oddities(a), None, 0),
    "install": lambda a: (run_install(a), None, 0),
    "config": lambda a: (run_config(a), 2, 0),
    "doctor": _doctor,
    "settings": lambda a: ({"stopped": "settings page"}, None, run_settings(a)),
    "uninstall": lambda a: (run_uninstall(a), None, 0),
    "briefing-refresh": lambda a: (run_briefing_refresh(a, sys.stdin), None, 0),
    "display-hook": lambda a: (run_display_hook(a, sys.stdin), None, 0),
    "process": lambda a: _partial(run_process(a)),
    "import": lambda a: _partial(run_import(a)),
}


def _route(args: argparse.Namespace) -> _Outcome | None:
    """What the command prints, or None for setup, which prints its own report."""
    if args.command in _HOOKS:
        return _run_hook(args)
    if args.command in _ROUTES:
        return _ROUTES[args.command](args)
    if args.command in COMMANDS:
        return _run_memory_command(args)
    return None


def _run_setup(args: argparse.Namespace) -> int:
    if args.apply:
        raise SetupError("setup only plans; install with `anamnema install --profile FILE --apply`")
    if args.save and not args.wizard:
        raise SetupError("--save requires --wizard; dry-run never writes an answer file")
    if args.keyring_guide:
        print(files("anamnema").joinpath("guides/keyring.md").read_text(encoding="utf-8"))
        return 0
    config = load_config(args.config)
    if args.backend:
        config = config.model_copy(update={"backend": args.backend})
    saved = False
    if args.wizard:
        questions = Questions(sys.stdin, sys.stderr)
        config = collect(config, questions)
        assistant = assistant_questions.ask(questions)
        if review(config, questions, args.save):
            save_answers(args.save, config)
            assistant_questions.save(assistant)
            saved = True
    report = plan(config, inspect_host(config))
    if args.wizard:
        report.update(mode="wizard", answers_saved=saved)
    print(json.dumps(report, indent=2))
    return 0 if report["prerequisites_found"] else 2


def _run_command(args: argparse.Namespace) -> int:
    outcome = _route(args)
    if outcome is None:
        return _run_setup(args)
    payload, indent, code = outcome
    print(json.dumps(coloured(payload), indent=indent))
    return code


def main(argv: list[str] | None = None) -> int:
    """Dispatch the selected workflow; unsupported execution fails visibly."""
    args = _parser().parse_args(argv)
    try:
        complete(args)
        return _run_command(args)
    except WizardCancelled, KeyboardInterrupt:
        print(
            json.dumps({"error": f"{args.command} cancelled; verified work, if any, is retained"}),
            file=sys.stderr,
        )
        return 130
    except SetupError as exc:
        print(json.dumps({"error": str(exc), "details": safe_details(exc)}), file=sys.stderr)
        return 2
