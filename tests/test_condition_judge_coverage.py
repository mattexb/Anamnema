"""A question whose time is already spent still gets its answer, handed over late."""

import sys
import time
from pathlib import Path

from test_condition_judge import STAND_IN, policy

from anamnema.condition_judge import Worker


def test_a_question_asked_with_no_time_left_is_answered_late_and_handed_over(
    tmp_path: Path,
) -> None:
    each = Worker((sys.executable, "-c", STAND_IN), tmp_path, policy(turns=5, late_seconds=5.0))
    arrived: list[list[str]] = []
    assert each.ask("holds: r1 r2", -1.0, arrived.append) is None
    deadline = time.monotonic() + 10
    while not arrived and time.monotonic() < deadline:
        time.sleep(0.05)
    assert arrived == [["r1", "r2"]]
    assert each.ask("holds: r3", 5.0) == ["r3"]


def test_a_late_answer_with_nobody_to_hand_it_to_is_dropped_and_the_worker_goes_on(
    tmp_path: Path,
) -> None:
    each = Worker((sys.executable, "-c", STAND_IN), tmp_path, policy(turns=5, late_seconds=5.0))
    assert each.ask("holds: r1", -1.0) is None
    deadline = time.monotonic() + 10
    answer = None
    while answer is None and time.monotonic() < deadline:
        time.sleep(0.1)
        answer = each.ask("holds: r2", 5.0)
    assert answer == ["r2"]


NOISY = """import json, sys
for line in sys.stdin:
    print(json.dumps({"type": "assistant"}), flush=True)
    print("", flush=True)
    print(json.dumps({"type": "result", "structured_output": {"holds": ["r1"]}}), flush=True)
"""


def test_events_before_the_result_are_skipped(tmp_path: Path) -> None:
    each = Worker((sys.executable, "-c", NOISY), tmp_path, policy(turns=5))
    assert each.ask("holds: r1", 5.0) == ["r1"]
    assert each.ask("holds: r1", 5.0) == ["r1"]


SLOW_RESULT = """import json, sys, time
for line in sys.stdin:
    print(json.dumps({"type": "assistant"}), flush=True)
    time.sleep(0.4)
    print(json.dumps({"type": "result", "structured_output": {"holds": ["r1"]}}), flush=True)
"""


def test_a_result_that_arrives_after_other_events_is_still_found(tmp_path: Path) -> None:
    each = Worker((sys.executable, "-c", SLOW_RESULT), tmp_path, policy(turns=5))
    assert each.ask("holds: r1", 5.0) == ["r1"]
