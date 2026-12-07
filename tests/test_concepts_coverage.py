"""Concept vocabulary: operators, guard problems, unparsable shell and unreadable lists."""

import json
from pathlib import Path

import pytest

from anamnema.concepts import (
    MEMORY_ORIGIN,
    Concept,
    Vocabulary,
    command_operators,
    guard,
    load_vocabulary,
    whole,
)
from anamnema.setup_config import SetupError

PIPELINE = Concept("pipelines", "Commands chained with a pipe.", ("pipeline",), (), ("|",))
TESTING = Concept("testing", "Running the tests.", ("pytest", "unit test"))
VOCABULARY = Vocabulary("v1", {"pipelines": PIPELINE, "testing": TESTING})


def reach(vocabulary: Vocabulary, action: dict[str, str]) -> set[str]:
    return vocabulary.of_action(
        "Bash", action["words"], "", frozenset(action.get("operators", "").split())
    )


def problems(concept: Concept, fires: str = "words", counter: str = "other") -> list[str]:
    return guard(
        VOCABULARY,
        concept,
        {"words": fires, "operators": ""},
        {"words": counter, "operators": ""},
        reach,
        alias_min_characters=4,
    )


def test_a_shell_operator_reaches_the_concept_that_is_about_it():
    assert VOCABULARY.of_action("Bash", "list files", "", frozenset({"|"})) == {"pipelines"}
    assert VOCABULARY.of_action("Bash", "list files", "", frozenset({"&&"})) == set()


def test_an_unusable_proposal_is_refused_with_every_reason():
    bad = Concept("Bad ID", " ", (), (".py", "x"), ("|", "?"))
    found = problems(bad)
    assert found[0].startswith("id 'Bad ID' is not a short lowercase slug")
    assert "no definition" in found
    assert "no way to recognise the action" not in found
    assert "not shell control operators: ['?']" in found
    assert "a file type is not a suffix like .py" in found


def test_a_proposal_without_any_way_to_recognise_the_action_is_refused():
    found = problems(Concept("silent", "It does nothing.", ()))
    assert found == ["no way to recognise the action"]


def test_an_existing_id_and_overlapping_or_short_aliases_are_refused():
    found = problems(Concept("testing", "Again.", ("test", "unit test run")))
    assert "id 'testing' already exists" in found
    assert any("overlaps testing's 'unit test'" in line for line in found)
    assert any(
        "shorter than 4 characters" in line for line in problems(Concept("tiny", "x", ("ab",)))
    )


def test_a_proposal_must_reach_its_own_example_and_not_its_counter_example():
    concept = Concept("deploying", "Shipping a build.", ("deploy",))
    assert problems(concept, fires="we deploy now", counter="we build") == []
    assert problems(concept, fires="we build", counter="we build") == [
        "its own example action does not reach it"
    ]
    assert problems(concept, fires="we deploy now", counter="deploy again") == [
        "its counter-example action reaches it"
    ]


def test_aliases_match_as_whole_words_only():
    assert whole("run").search("please run it")
    assert not whole("run").search("running")


def test_unbalanced_quotes_name_no_operators():
    assert command_operators("echo 'unterminated | cat") == frozenset()
    assert command_operators("cat file | grep x && echo done") == frozenset({"|", "&&"})
    assert command_operators("echo 'a | b'") == frozenset()


@pytest.mark.parametrize(
    "content",
    [None, "{broken", b"\xff\xfe", "[]", json.dumps({"version": 1}), json.dumps({"concepts": {}})],
)
def test_an_unreadable_vocabulary_is_a_setup_error(tmp_path: Path, content: object):
    path = tmp_path / "concepts.json"
    if isinstance(content, bytes):
        path.write_bytes(content)
    elif isinstance(content, str):
        path.write_text(content, encoding="utf-8")
    with pytest.raises(SetupError, match="concept vocabulary not readable"):
        load_vocabulary(path)


def test_an_empty_alias_is_refused_and_never_matches():
    # an empty alias fired on unrelated actions.
    empty = Concept("blank-thing", "Something.", ("", "blank-cmd"), origin=MEMORY_ORIGIN)
    assert "an empty alias" in problems(empty, fires="blank-cmd run")
    assert not Concept("blank", "Nothing.", ("  ",), origin=MEMORY_ORIGIN).names("a  b")


def test_an_unconfirmed_one_word_alias_fires_only_as_the_command_run():
    # a word inside a command's arguments fired a proposed concept.
    from anamnema.concepts import UNCONFIRMED, command_heads

    proposed = Concept(
        "remote-copy", "Copying.", ("scp", "rsync -a"), status=UNCONFIRMED, origin=MEMORY_ORIGIN
    )
    heads = command_heads("sudo /usr/bin/scp a b && FOO=1 env rsync -a c d | tee log")
    assert heads == {"scp", "rsync", "tee"}
    assert proposed.names("scp a b", heads)
    question = 'memory recall "who ran scp last"'
    assert not proposed.names(question, command_heads(question))
    assert proposed.names("rsync -a c d", frozenset())
    assert Concept("c", "C.", ("scp",), origin=MEMORY_ORIGIN).names(question, frozenset())
    assert command_heads('echo "unclosed') == frozenset()
