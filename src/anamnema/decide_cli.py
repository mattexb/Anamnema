"""A decision challenged and kept as one decision note (KinTools 0.9.9 ``decide``, task #172).

The whole challenge is written at once: the decision, the strongest case for it, each risk found
against it, the verdict and how well it holds. It is stored through the hand-written ``remember``
path as a note of kind ``decision``; nothing tells the caller what to write next.
"""

from __future__ import annotations

import argparse

from anamnema.setup_config import SetupError

KIND = "decision"


def add_decide_arguments(command: argparse.ArgumentParser) -> None:
    """The parts of a challenged decision, and where it belongs."""
    command.add_argument("--decision", required=True, help="the decision, self-contained")
    command.add_argument(
        "--for", dest="case_for", required=True, help="the strongest case for it, stated first"
    )
    command.add_argument(
        "--risk", action="append", default=[], help="one risk found against it (repeatable)"
    )
    command.add_argument("--verdict", required=True, help="what stands after the risks")
    command.add_argument(
        "--holds", type=float, required=True, help="how well it holds: 1.0 solid, 0.0 gone"
    )
    command.add_argument("--author", help="who decides (default: the instance)")
    command.add_argument("--session", help="the session it belongs to")
    command.add_argument("--record", help="the transcript record it rests on")
    command.add_argument("--project", help="the project it belongs to, without --record")


def decision_text(
    decision: str, case_for: str, risks: list[str], verdict: str, holds: float
) -> str:
    """The note: every part named, so it reads alone in a search."""
    parts = [f"Decision: {decision.strip()}", f"Strongest case for it: {case_for.strip()}"]
    parts += [f"Risk {number}: {risk.strip()}" for number, risk in enumerate(risks, start=1)]
    parts.append(f"Verdict (holds {holds:.2f} of 1.00): {verdict.strip()}")
    return "\n".join(parts)


def decision_args(args: argparse.Namespace) -> argparse.Namespace:
    """The ``remember`` arguments that store the decision as one note.

    Raises:
        SetupError: When a part is blank, no risk is given or ``holds`` is outside 0..1.
    """
    texts = [args.decision, args.case_for, args.verdict, *args.risk]
    if not args.risk or any(not text.strip() for text in texts):
        raise SetupError("a decision needs its decision, case for, verdict and a risk")
    if not 0.0 <= args.holds <= 1.0:
        raise SetupError("--holds is how well the decision holds, from 0.0 to 1.0")
    text = decision_text(args.decision, args.case_for, args.risk, args.verdict, args.holds)
    return argparse.Namespace(
        **{**vars(args), "kind": KIND, "text": text, "entity": [], "event_time": None}
    )
