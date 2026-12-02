"""A naming batch over its bound or naming one note twice never reaches the model."""

import pytest

from anamnema.extraction_config import extraction_config
from anamnema.llama_provider import LlamaProvider
from anamnema.naming_policy import naming_policy
from anamnema.naming_writer import NamingWriter
from anamnema.setup_config import Endpoint, SetupError


def test_a_batch_over_the_bound_or_repeating_a_note_is_refused(model_service) -> None:
    provider = LlamaProvider(
        Endpoint(host="127.0.0.1", port=model_service.port),
        extraction_config(),
        model_service.model_file,
    )
    writer = NamingWriter(provider, naming_policy())
    repeated = [{"id": "same", "text": "One."}, {"id": "same", "text": "Two."}]
    over = [{"id": f"n{i}", "text": "Text."} for i in range(writer.policy.batch + 1)]
    for notes in (repeated, over):
        with pytest.raises(SetupError, match="exceeds configured bounds or repeats a note"):
            writer.judge(notes, {})
    assert not model_service.calls
