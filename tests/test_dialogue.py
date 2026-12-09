"""A prompt's meaning: its own words, what it quotes, and the dialogue before it."""

import json
import math

import pytest

from anamnema.dialogue import recent_dialogue, split_quoted
from anamnema.memory_engine import mixed
from anamnema.recall_hook import prompt_meaning, recall_policy


def _transcript(tmp_path, entries):
    path = tmp_path / "session.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
    return path


def _user(text, **flags):
    return {"type": "user", "message": {"role": "user", "content": text}, **flags}


def _assistant(*texts):
    blocks = [{"type": "text", "text": t} for t in texts]
    blocks.append({"type": "tool_use", "name": "Read", "input": {}})
    return {"type": "assistant", "message": {"role": "assistant", "content": blocks}}


def test_split_quoted_keeps_the_request_and_collects_what_it_quotes():
    request, quoted = split_quoted('fix the "retention window" now\n> the old line\n```\ncode\n```')
    assert request == "fix the now"
    # Fenced blocks are taken first, then quoted lines, then quoted spans.
    assert quoted.split("\n") == ["code", "the old line", "retention window"]


def test_recent_dialogue_reads_only_dialogue_newest_last_within_bounds(tmp_path):
    path = _transcript(
        tmp_path,
        [
            _user("first question"),
            _assistant("first answer"),
            _user("<task-notification>not dialogue</task-notification>"),
            _user("meta line", isMeta=True),
            {"type": "user", "message": {"content": [{"type": "tool_result"}]}},
            _assistant("second answer", "with a second block"),
            _user("the prompt"),
        ],
    )
    assert recent_dialogue(path, 3, 1000, 4_000_000) == [
        "first answer",
        "second answer\nwith a second block",
        "the prompt",
    ]
    # The budget fills from the newest message back, so the older one is cut.
    assert recent_dialogue(path, 3, 15, 4_000_000) == ["secon", "the prompt"]
    assert recent_dialogue(path, 0, 1000, 4_000_000) == []
    assert recent_dialogue(tmp_path / "missing.jsonl", 3, 1000, 4_000_000) == []


def test_recent_dialogue_reads_a_long_transcript_from_its_end(tmp_path):
    entries = [_user(f"message {i}") for i in range(5000)]
    path = _transcript(tmp_path, entries)
    assert recent_dialogue(path, 2, 1000, 200) == ["message 4998", "message 4999"]


def test_mixed_weighs_the_context_and_normalizes():
    vector = mixed((1.0, 0.0), (0.0, 1.0), 0.3)
    assert math.isclose(math.hypot(*vector), 1.0)
    assert vector[0] > vector[1] > 0
    assert mixed((1.0, 0.0), (0.0, 1.0), 0.0) == (1.0, 0.0)


def test_prompt_meaning_alone_at_weight_one_and_with_dialogue_below(tmp_path):
    path = _transcript(tmp_path, [_user("earlier question"), _assistant("earlier answer")])
    payload = {"transcript_path": str(path)}
    shipped = recall_policy()
    assert prompt_meaning('fix the "window" now', payload, shipped) == ('fix the "window" now', "")
    weighed = shipped.model_copy(
        update={"request_weight": 0.7, "dialogue_messages": 4, "dialogue_characters": 1200}
    )
    asked, context = prompt_meaning('fix the "window" now', payload, weighed)
    assert asked == "fix the now"
    assert context == "window\nearlier question\nearlier answer"


def test_prompt_meaning_drops_the_prompt_when_it_is_the_transcripts_last_line(tmp_path):
    path = _transcript(tmp_path, [_assistant("before"), _user("the prompt itself here")])
    weighed = recall_policy().model_copy(
        update={"request_weight": 0.7, "dialogue_messages": 4, "dialogue_characters": 1200}
    )
    asked, context = prompt_meaning(
        "the prompt itself here", {"transcript_path": str(path)}, weighed
    )
    assert (asked, context) == ("the prompt itself here", "before")


@pytest.mark.parametrize("weight", [0.0, 1.5])
def test_request_weight_is_bounded(weight):
    with pytest.raises(ValueError):
        recall_policy().model_validate({**recall_policy().model_dump(), "request_weight": weight})


def test_unreadable_or_odd_lines_are_skipped_and_a_folder_reads_as_nothing(tmp_path):
    path = tmp_path / "odd.jsonl"
    body = "\n".join(["not json", "[1, 2]", json.dumps(_user("kept message"))])
    path.write_text(body, encoding="utf-8")  # no final newline: the first line is the tail
    assert recent_dialogue(path, 3, 1000, 4_000_000) == ["kept message"]
    assert recent_dialogue(tmp_path, 3, 1000, 4_000_000) == []
    blank = tmp_path / "blank.jsonl"
    blank.write_text("\n" + json.dumps(_user("only")) + "\n", encoding="utf-8")
    assert recent_dialogue(blank, 3, 1000, 4_000_000) == ["only"]


def test_the_engine_mixes_a_context_into_the_question_vector():
    from anamnema.memory_engine import MemoryEngine

    class Encoder:
        def encode(self, texts, passage):
            vectors = [(1.0, 0.0) if text == "asked" else (0.0, 1.0) for text in texts]
            return tuple(vectors)

    class Retriever:
        settings = type("S", (), {"max_question_characters": 100})()

        def recall(self, instance, question, vector, *args):
            return {"vector": vector}

    engine = object.__new__(MemoryEngine)
    engine.encoder, engine.retriever, engine.pictures = Encoder(), Retriever(), None
    plain = engine.search("i", "asked")
    assert plain["vector"] == (1.0, 0.0)
    joined = engine.search("i", "asked", context="around", context_weight=0.3)
    assert joined["vector"] == mixed((1.0, 0.0), (0.0, 1.0), 0.3)


def test_the_hook_search_sends_a_context_only_with_a_weight():
    from anamnema.recall_hook import Search

    sent = []
    search = Search("http://x/search", "b", lambda _u, body, _t, _p: sent.append(body) or {}, 0.0)
    policy = recall_policy()
    search.notes("q", policy)
    search.notes("q", policy, "around", 0.3)
    search.notes("q", policy, "around", 0.0)
    assert "context" not in sent[0]
    assert sent[1]["context"] == "around"
    assert sent[1]["context_weight"] == 0.3
    assert "context" not in sent[2]


def test_a_transcript_that_cannot_be_read_has_no_dialogue(tmp_path):
    path = _transcript(tmp_path, [_user("hidden")])
    path.chmod(0o000)
    try:
        assert recent_dialogue(path, 3, 1000, 4_000_000) == []
    finally:
        path.chmod(0o600)
