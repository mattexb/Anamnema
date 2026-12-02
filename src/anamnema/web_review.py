"""Each fact of a web capture checked against the whole answer it came from.

Ported from the source project (``web_review.py``, a task, 2026-12-02). Matteo, 2026-12-01, after the
capture of two searches was rated: every fact was right and sourced, yet one read alone claimed
more than the answer did (it lost the case it held in) and one said nothing at all. Splitting an
answer into facts is where a condition gets lost, so a second judge call reads the facts beside
the full answer and gives each a verdict: ``keep`` it, ``condition`` (its text again with the
answer's condition, case, scope, subject or source put back), or ``drop`` (it says nothing a
reader could use). The judge is the extraction's own: tool-free, answering a strict schema.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from anamnema.setup_config import SetupError, StrictModel
from anamnema.speech import scrub_prose
from anamnema.speech_policy import SpeechPolicy

if TYPE_CHECKING:
    from anamnema.web_extract import Judge, WebExtractPolicy

LABEL = "f{}"


class WebCheck(StrictModel):
    """The judge's verdict on one fact."""

    fact: str
    verdict: Literal["keep", "condition", "drop"]
    text: str


class WebChecks(StrictModel):
    """The judge's verdicts on every fact of one capture."""

    checks: tuple[WebCheck, ...]


def web_review_prompt(policy: WebExtractPolicy, path: Path | None = None) -> str | None:
    """The review prompt the policy names, read beside the policy file; None when it names none.

    Raises:
        SetupError: When the named prompt cannot be read.
    """
    if policy.review_prompt_file is None:
        return None
    folder = path.parent if path else files("anamnema").joinpath("config")
    try:
        prompt = folder.joinpath(policy.review_prompt_file).read_text(encoding="utf-8")
    except OSError as exc:
        raise SetupError(f"invalid web review prompt ({type(exc).__name__})") from exc
    if any(mark not in prompt for mark in ("{source}", "{text}", "{facts}")):
        raise SetupError("web review prompt must hold {source}, {text} and {facts}")
    return prompt


def facts_block(facts: Sequence[dict[str, str]]) -> str:
    """The facts as the review prompt lists them, one labelled line each."""
    return "\n".join(f"{LABEL.format(n + 1)}: {fact['text']}" for n, fact in enumerate(facts))


def _verdicts(answer: WebChecks, count: int) -> dict[str, WebCheck]:
    """One verdict per fact label, refused when a label is missing, repeated or unknown."""
    labels = {LABEL.format(n + 1) for n in range(count)}
    found: dict[str, WebCheck] = {}
    for check in answer.checks:
        if check.fact not in labels or check.fact in found:
            raise SetupError(f"web: the review names fact {check.fact[:12]!r} wrongly")
        if check.verdict == "condition" and not check.text.strip():
            raise SetupError(f"web: the review puts a condition back on {check.fact} with no text")
        found[check.fact] = check
    if found.keys() != labels:
        raise SetupError("web: the review left facts without a verdict")
    return found


def reviewed(
    facts: list[dict[str, str]], prompt: str, judge: Judge, speech: SpeechPolicy
) -> list[dict[str, str]]:
    """The facts after their review: kept, rewritten with their condition, or dropped.

    ``prompt`` is the review prompt already holding the source and the answer; ``{facts}`` in it
    takes the labelled facts.

    Raises:
        SetupError: When the judge fails or does not give one verdict per fact.
    """
    if not facts:
        return facts
    answer = judge.judge(prompt.replace("{facts}", facts_block(facts)), WebChecks).answer
    verdicts = _verdicts(answer, len(facts))
    kept: list[dict[str, str]] = []
    for n, fact in enumerate(facts):
        check = verdicts[LABEL.format(n + 1)]
        if check.verdict == "drop":
            continue
        if check.verdict == "condition":
            fact = {**fact, "text": scrub_prose(check.text.strip(), speech)[0]}
        kept.append(fact)
    return kept
