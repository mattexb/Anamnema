"""Native capture requests the hook refuses: not an object, oversized text, too many marks."""

from typing import Any

import pytest
from test_capture_events import event_queue as event_queue
from test_capture_events import payload

from anamnema.capture_events import request_from_event
from anamnema.marked_capture import capture_policy
from anamnema.setup_config import SetupError


@pytest.mark.parametrize("data", ["a string", ["a", "list"], 7, None])
def test_a_hook_input_that_is_not_an_object_is_refused(event_queue: Any, data: Any) -> None:
    queue = event_queue
    with pytest.raises(SetupError, match="must be a JSON object"):
        request_from_event(data, "stop", queue.deployment, queue.policy)
    assert not queue.deployment.state_root.exists()


def test_a_marked_line_longer_than_the_bound_is_not_expected(event_queue: Any) -> None:
    queue = event_queue
    limit = capture_policy().max_text_characters
    message = "fact: " + "x" * (limit + 1)
    long_mark_payload = payload(queue, message)
    with pytest.raises(SetupError, match="expectation text exceeds configured bound"):
        request_from_event(long_mark_payload, "stop", queue.deployment, queue.policy)
    assert not queue.deployment.state_root.exists()


def test_more_marked_lines_than_the_bound_are_not_expected(event_queue: Any) -> None:
    queue = event_queue
    count = capture_policy().max_marks + 1
    message = "\n".join(f"fact: Line number {n}." for n in range(count))
    assert len(message) < queue.policy.max_message_characters
    many_marks_payload = payload(queue, message)
    with pytest.raises(SetupError, match="expectation count exceeds configured bound"):
        request_from_event(many_marks_payload, "stop", queue.deployment, queue.policy)
    assert not queue.deployment.state_root.exists()
