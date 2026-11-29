"""``anamnema brief-ask``: a subject in words becomes a briefing; ``subject-report`` counts asks.

Ported from the source project (7b8d1c9, alignment feature 12, 2026-11-28): ``run_brief_ask``,
``_already_held``, ``_start_brief`` and ``run_subject_report`` of ``cli/briefings.py``. A
subject with no notes builds nothing and says so; one whose notes a ready held briefing already
covers builds nothing and names it, unless ``--refocus``; one whose notes wait on a stored page
not read yet is pointed at that page. Otherwise the briefing is built from the resolved
selectors and its first page delivered into the session's stack as a required read.

On one machine there is no job runner, so the build runs in the call and the page is held when
it returns, where the source project starts it detached and announces it at a later prompt. A briefing is
named by its content-addressed bundle id; ``--under`` records the briefing it narrows.
"""

import argparse
from pathlib import Path
from typing import Any, cast

from pydantic import ValidationError

from anamnema.briefing_builder import BriefBuilder
from anamnema.briefing_files import BriefFiles, brief_file_policy
from anamnema.briefing_policy import briefing_policy
from anamnema.briefing_select import BriefSelector
from anamnema.briefing_stack import BriefStack, stack_policy
from anamnema.continuity import Continuity
from anamnema.continuity_config import continuity_config, continuity_policy
from anamnema.continuity_state import source_text
from anamnema.delivery_log import BRIEFING_CHANNEL, record_delivery
from anamnema.graph_store import GraphStore
from anamnema.hook_session import load_session, state_path
from anamnema.judge_config import JudgeConfig, judge_policy
from anamnema.memory_sources import SourceLookup
from anamnema.native_judge import NativeJudge
from anamnema.recall_hook import recall_deployment
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import SetupError
from anamnema.speech_policy import speech_policy
from anamnema.subject_log import (
    CONTINUED,
    COVERED,
    NOTHING_STORED,
    ON_PAGE,
    REQUEST,
    STARTED,
    Held,
    continuation,
    counts,
    covered_by,
    held_in,
    log,
    log_path,
    on_page,
    subject_policy,
)
from anamnema.subjects import Resolved, resolve


def add_brief_ask_arguments(parser: argparse.ArgumentParser) -> None:
    """The subject in words, the session it is asked in, and where its briefing is held."""
    parser.add_argument("--subject", required=True, help="the subject in your words")
    parser.add_argument("--session", required=True)
    parser.add_argument("--under", default="", help="the held briefing this one narrows")
    parser.add_argument("--refocus", action="store_true", help="build even when covered")
    parser.add_argument("--deployment", type=Path, required=True, help="the recall deployment")
    parser.add_argument("--subject-config", type=Path)
    add_held_arguments(parser)
    parser.add_argument("--judge-config", type=Path)
    parser.add_argument("--judge-policy", type=Path)


def add_held_arguments(parser: argparse.ArgumentParser) -> None:
    """Where the session's briefings and their stack live."""
    parser.add_argument("--briefing-root", type=Path, required=True)
    parser.add_argument("--briefing-files-config", type=Path)
    parser.add_argument("--briefing-config", type=Path)
    parser.add_argument("--stack-root", type=Path, required=True)
    parser.add_argument("--stack-config", type=Path)
    parser.add_argument("--continuity-config", type=Path, required=True)
    parser.add_argument("--continuity-policy", type=Path)


def held_briefings(stack: BriefStack, files: BriefFiles, instance: str, session: str) -> list[Held]:
    """The briefings the session holds, as a request sees them (``subject_log.held_in``)."""
    return held_in(stack.root, stack.policy, files, instance, session)


def stack_of(args: argparse.Namespace) -> tuple[BriefStack, BriefFiles]:
    """The session's stack and the bundles it holds, for the assistant of the deployment."""
    config = continuity_config(args.continuity_config)
    if config.instance != args.instance:
        raise SetupError("briefing assistant differs from the continuity deployment")
    files = BriefFiles(args.briefing_root, brief_file_policy(args.briefing_files_config))
    stack = BriefStack(
        args.stack_root,
        files,
        Continuity(config, continuity_policy(args.continuity_policy)),
        briefing_policy(args.briefing_config),
        stack_policy(args.stack_config),
    )
    return stack, files


def _state_file(args: argparse.Namespace) -> Path:
    """The session's hook state file, beside which its subject and delivery logs live."""
    deployment = recall_deployment(args.deployment)
    path = state_path(deployment.state_dir, args.session) if deployment.state_dir else None
    if path is None:
        raise SetupError("brief-ask needs the recall deployment's state_dir and a plain session")
    return path


def _log_place(args: argparse.Namespace) -> tuple[Path, int]:
    """The session's subject log and the owner's message the request comes at."""
    deployment = recall_deployment(args.deployment)
    if deployment.instance != args.instance or deployment.state_dir is None:
        raise SetupError("brief-ask needs the instance's recall deployment with its state_dir")
    path = state_path(deployment.state_dir, args.session)
    if path is None:
        raise SetupError("session id is not a plain token")
    return log_path(deployment.state_dir, args.session), load_session(path).messages


def run_brief_ask(
    args: argparse.Namespace, store: GraphStore, encoder: CPUEncoder, sources: SourceLookup
) -> dict[str, Any]:
    """Turn the subject into selectors, check what the session already holds, and build."""
    record, message = _log_place(args)
    policy = subject_policy(args.subject_config)
    vector = encoder.encode([args.subject], passage=False)[0]
    found = resolve(store, vector, args.instance, policy)
    if not found.selectors:
        log(
            record, REQUEST, message, subject=args.subject, under=args.under, outcome=NOTHING_STORED
        )
        return {
            "subject": args.subject,
            "status": NOTHING_STORED,
            "line": f"Nothing stored yet about {args.subject}; no briefing was started.",
        }
    stack, files = stack_of(args)
    held = held_briefings(stack, files, args.instance, args.session)
    asked, outcome = args.subject, STARTED
    if not args.refocus:
        tail = continuation(held, found.notes, args.subject)
        if tail is not None:
            # Asked again while a held briefing left notes of it unread: read them now, under
            # that briefing and with its question (the source project ``_start_tail``).
            holder, left = tail
            found = Resolved([BriefSelector(kind="note", value=n) for n in left], left, [])
            args = argparse.Namespace(
                **{**vars(args), "subject": holder.question, "under": holder.name}
            )
            outcome = CONTINUED
        else:
            answer = _already_held(args, held, found.notes, record, message)
            if answer is not None:
                return answer
    builder = BriefBuilder(
        store,
        sources,
        _judge(args),
        briefing_policy(args.briefing_config),
        speech_policy(args.speech_config),
        files,
    )
    built = builder.build(args.instance, args.subject, tuple(found.selectors), args.under)
    delivered = (
        stack.deliver(args.session, str(built["briefing"])) if built["status"] == "ready" else None
    )
    if delivered:
        state = _state_file(args)
        turn = (load_session(state).messages, load_session(state).windows)
        cited = [str(n) for n in cast(list[object], built["metadata"].get("cited") or [])]
        record_delivery(state, BRIEFING_CHANNEL, turn, cited, briefing=built["briefing"])
    log(
        record,
        REQUEST,
        message,
        subject=args.subject,
        under=args.under,
        name=built["briefing"],
        outcome=outcome,
        asked=asked if outcome == CONTINUED else "",
        status=built["status"],
        refocus=args.refocus,
        notes=len(found.notes),
        holders=[h["selector"] for h in found.holders],
    )
    line = (
        f"Briefing {built['briefing']} is ready and held: read it now."
        if delivered
        else f"Briefing {built['briefing']} ended {built['status']}: not held, see its review."
    )
    return {
        "subject": args.subject,
        "name": built["briefing"],
        "parent": args.under,
        "status": built["status"],
        "notes": len(found.notes),
        "holders": found.holders,
        "required_read": delivered["required_read"] if delivered else None,
        "continues": args.under if outcome == CONTINUED else None,
        "line": line,
    }


def _judge(args: argparse.Namespace) -> NativeJudge:
    if args.judge_config is None:
        raise SetupError("brief-ask needs --judge-config to build a briefing")
    policy = judge_policy(args.judge_policy)
    try:
        deployment = JudgeConfig.model_validate_json(
            source_text(args.judge_config, policy.max_input_bytes)
        )
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError("native judge configuration cannot be read or validated") from exc
    return NativeJudge(deployment, policy)


def _already_held(
    args: argparse.Namespace, held: list[Held], notes: list[str], record: Path, message: int
) -> dict[str, Any] | None:
    """The answer when a held briefing already covers the subject's notes, or holds them on a
    page not read yet (both logged); None when a briefing should be built."""
    cover = covered_by(held, notes)
    if cover is not None:
        log(
            record,
            REQUEST,
            message,
            subject=args.subject,
            under=args.under,
            outcome=COVERED,
            covered_by=cover.name,
            notes=len(notes),
        )
        return {
            "subject": args.subject,
            "status": COVERED,
            "covered_by": cover.name,
            "notes": len(notes),
            "line": (
                f"Briefing {cover.name} ({cover.question}) already covers all {len(notes)} "
                "notes on this; read it. No briefing was started. For a different focus on the "
                "same notes, ask again with --refocus."
            ),
        }
    stored = on_page(held, notes)
    if stored is None:
        return None
    holder, page = stored
    log(
        record,
        REQUEST,
        message,
        subject=args.subject,
        under=args.under,
        outcome=ON_PAGE,
        covered_by=holder.name,
        page=page,
        notes=len(notes),
    )
    return {
        "subject": args.subject,
        "status": ON_PAGE,
        "covered_by": holder.name,
        "page": page,
        "notes": len(notes),
        "line": (
            f"Briefing {holder.name} ({holder.question}) holds these notes, some on a page not "
            f"read yet: read page {page} (anamnema briefing read --briefing {holder.name} "
            f"--page {page}). No briefing was started. For a different focus, ask again with "
            "--refocus."
        ),
    }


def run_subject_report(args: argparse.Namespace) -> dict[str, Any]:
    """The session's reminder and request counts."""
    record, _ = _log_place(args)
    return {"session": args.session, **counts(record)}
