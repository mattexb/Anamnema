"""Capture queue refusals: invalid journals, repeated jobs, bad retries and archival requests."""

from pathlib import Path

import pytest
from test_capture_queue import job
from test_capture_queue import queue as queue

from anamnema.archive_models import digest
from anamnema.capture_queue import CaptureQueue
from anamnema.private_files import PrivateStateBusy
from anamnema.setup_config import SetupError


def test_a_journal_that_repeats_a_job_identity_is_refused_not_repaired(queue: CaptureQueue):
    request = job(queue)
    queue.enqueue(request)
    state = queue.inspect()
    broken = state.model_copy(update={"failed": (request,)})
    path = queue.folder / queue.policy.state_file
    queue.files.save(path, broken.model_dump_json().encode("utf-8"))
    with pytest.raises(SetupError, match="invalid or exceeds configured bounds"):
        queue.inspect()
    assert path.read_bytes() == broken.model_dump_json().encode("utf-8")


def test_a_selection_of_another_session_is_not_enqueued(queue: CaptureQueue):
    request = job(queue)
    foreign = request.model_copy(
        update={"selection": request.selection.model_copy(update={"session": "another"})}
    )
    with pytest.raises(SetupError, match="ownership or event differs"):
        queue.enqueue(foreign)
    assert queue.inspect().pending == ()


def test_the_same_job_cannot_be_enqueued_twice(queue: CaptureQueue):
    request = job(queue)
    queue.enqueue(request)
    with pytest.raises(SetupError, match="repeats a job identity"):
        queue.enqueue(request)
    assert queue.inspect().pending == (request,)


def test_a_journal_that_would_outgrow_its_byte_bound_is_not_written(queue: CaptureQueue):
    queue.enqueue(job(queue))
    path = queue.folder / queue.policy.state_file
    size = len(path.read_bytes())
    before = path.read_bytes()
    queue.policy = queue.policy.model_copy(update={"max_state_bytes": size + 10})
    oversized_job = job(queue)
    with pytest.raises(SetupError, match="exceeds configured byte bound"):
        queue.enqueue(oversized_job)
    assert path.read_bytes() == before


def test_a_queue_folder_that_is_a_symlink_is_refused(queue: CaptureQueue, tmp_path: Path):
    real = tmp_path / "real-state"
    real.mkdir()
    queue.deployment.state_root.symlink_to(real)
    with pytest.raises(SetupError, match="cannot be a symlink"):
        queue.inspect()


def test_a_journal_lock_that_stays_busy_ends_the_wait(queue: CaptureQueue):
    queue.enqueue(job(queue))
    queue.policy = queue.policy.model_copy(update={"lock_wait_seconds": 0.05})
    with queue.files.locked(queue.folder / queue.policy.lock_file):
        waiting_job = job(queue)
        with pytest.raises(PrivateStateBusy):
            queue.enqueue(waiting_job)
    assert len(queue.inspect().pending) == 1


def test_a_failure_category_cannot_carry_payload_text(queue: CaptureQueue):
    request = job(queue)
    queue.enqueue(request)
    with pytest.raises(SetupError, match="must not contain payload text"):
        queue.failed(request, "the transcript said: secret")


def test_a_retry_needs_a_reason_a_valid_digest_and_a_failed_request(queue: CaptureQueue):
    request = job(queue)
    queue.enqueue(request)
    queue.failed(request, "configuration_changed")
    with pytest.raises(SetupError, match="bounded reason"):
        queue.retry(request.id, "   ")
    with pytest.raises(SetupError, match="invalid capture retry configuration identity"):
        queue.retry(request.id, "Repaired.", "not-a-digest")
    with pytest.raises(SetupError, match="must name a terminal failed request"):
        queue.retry("absent-id", "Repaired.")
    assert queue.inspect().failed[0].id == request.id


def test_a_retry_into_a_full_queue_is_refused_and_keeps_the_failure(queue: CaptureQueue):
    queue.policy = queue.policy.model_copy(update={"max_pending": 1})
    first, second = job(queue), job(queue)
    queue.enqueue(first)
    queue.failed(first, "configuration_changed")
    queue.enqueue(second)
    with pytest.raises(SetupError, match="queue is full; retry not applied"):
        queue.retry(first.id, "Repaired.")
    assert [item.id for item in queue.inspect().failed] == [first.id]


@pytest.mark.parametrize(
    ("digest_text", "reason"),
    [("0" * 64, "  "), ("not-a-digest", "Archived."), ("0" * 63, "Archived.")],
)
def test_an_archival_needs_a_failed_request_a_digest_and_a_reason(
    queue: CaptureQueue, digest_text: str, reason: str
):
    request = job(queue)
    queue.enqueue(request)
    queue.failed(request, "configuration_changed")
    failed = queue.inspect().failed[0]
    with pytest.raises(SetupError, match="archival needs a failed request"):
        queue.retire(failed, digest_text, reason)
    archive_digest = digest("archive")
    with pytest.raises(SetupError, match="archival needs a failed request"):
        queue.retire(request, archive_digest, "Archived.")
    assert queue.inspect().failed == (failed,)
