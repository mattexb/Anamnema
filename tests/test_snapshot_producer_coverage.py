"""Snapshot producer: a trigger it does not know and a model name it cannot pass to a command."""

import pytest
from test_continuity import continuity as continuity
from test_snapshot_producer import producer as producer
from test_snapshot_producer import transcript

from anamnema.setup_config import SetupError


def test_a_trigger_that_is_not_allowed_starts_no_worker(producer, tmp_path):
    path = transcript(tmp_path)
    with pytest.raises(SetupError, match="unsupported snapshot trigger"):
        producer.produce("session-one", path, "whenever")
    assert not producer.worker.input_root.exists()


@pytest.mark.parametrize("model", ["two words", "-leading-dash", "semi;colon", "$(command)"])
def test_a_model_identifier_that_is_not_a_plain_name_starts_no_worker(producer, tmp_path, model):
    producer.worker = producer.worker.model_copy(update={"model": model})
    path = transcript(tmp_path)
    with pytest.raises(SetupError, match="model identifier is invalid"):
        producer.produce("session-one", path, "manual")
    assert not producer.worker.input_root.exists()
