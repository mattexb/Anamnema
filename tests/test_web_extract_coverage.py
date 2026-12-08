"""The web-extract command end to end, with a real child process as the judge."""

import argparse
import json
import sys
from pathlib import Path

import pytest
from test_web_extract import FakeJudge, setup

from anamnema.judge_config import JudgeConfig
from anamnema.setup_config import SetupError
from anamnema.speech_policy import speech_policy
from anamnema.web_capture import WebCall, WebCapture, web_capture_policy
from anamnema.web_extract import add_web_extract, run_web_extract, web_extract_policy, web_judge

# The review prompt lists the split facts under this heading; the split prompt has none.
WORKER = """import json, pathlib, sys
given = sys.stdin.buffer.read()
name = "review.json" if b"=== FACTS ===" in given else "reply.json"
print(pathlib.Path(name).read_text(encoding="utf-8"))
"""

FACT = {
    "text": "Water boils at 100 C at sea level.",
    "source": "search answer",
    "basis": "search answer",
    "date": "not stated",
}


def reply(folder: Path, value: object) -> None:
    (folder / "reply.json").write_text(json.dumps(value), encoding="utf-8")


def answer(facts: list[dict[str, str]]) -> dict[str, object]:
    return {
        "is_error": False,
        "subtype": "success",
        "modelUsage": {"fixture-model": {}},
        "structured_output": {"facts": facts},
    }


@pytest.fixture
def deployment(tmp_path: Path) -> argparse.Namespace:
    worker = tmp_path / "judge-worker"
    worker.write_text(f"#!{sys.executable}\n" + WORKER, encoding="utf-8")
    worker.chmod(0o700)
    home = tmp_path / "judge-home"
    home.mkdir()
    config = tmp_path / "judge.json"
    config.write_text(
        JudgeConfig(executable=worker, cwd=home, model="explicit-fixture").model_dump_json(),
        encoding="utf-8",
    )
    web, facts = tmp_path / "web", tmp_path / "facts"
    call = WebCall("s1", "WebSearch", "toolu_1", {"query": "kettle"}, "Water boils at 100 C.")
    WebCapture(web, web_capture_policy(), speech_policy()).save(call)
    parser = argparse.ArgumentParser()
    add_web_extract(parser)
    args = parser.parse_args(
        ["--web-dir", str(web), "--facts-dir", str(facts), "--judge-config", str(config)]
    )
    args.home = home
    return args


def test_the_command_extracts_a_waiting_capture_and_counts_it(deployment):
    reply(deployment.home, answer([FACT]))
    checks = [{"fact": "f1", "verdict": "keep", "text": ""}]
    (deployment.home / "review.json").write_text(
        json.dumps({**answer([]), "structured_output": {"checks": checks}}), encoding="utf-8"
    )
    assert run_web_extract(deployment) == {"extracted": 1, "facts": 1, "failed": [], "waiting": 0}
    written = list(deployment.facts_dir.rglob("*.json"))
    assert len(written) == 1
    assert json.loads(written[0].read_text(encoding="utf-8"))["facts"][0]["text"] == FACT["text"]
    assert run_web_extract(deployment) == {"extracted": 0, "facts": 0, "failed": [], "waiting": 0}


def test_the_command_reports_a_failed_capture_without_its_text(deployment):
    reply(deployment.home, {"is_error": True, "subtype": "error", "modelUsage": {}})
    report = run_web_extract(deployment)
    assert report["extracted"] == 0
    assert report["facts"] == 0
    assert report["waiting"] == 1
    assert len(report["failed"]) == 1
    assert report["failed"][0]["error"]
    assert FACT["text"] not in json.dumps(report)


def test_an_unreadable_judge_configuration_is_refused(tmp_path):
    extract, _ = web_extract_policy()
    with pytest.raises(SetupError, match="native judge configuration"):
        web_judge(tmp_path / "missing.json", extract, lambda entry, field: "unused")


def test_a_claim_that_is_still_fresh_is_left_with_its_worker(tmp_path):
    extractor, _, _ = setup(tmp_path, FakeJudge())
    waiting = extractor.waiting()
    assert len(waiting) == 1
    claimed_folder = waiting[0].parent / web_extract_policy()[0].claimed_folder
    claimed_folder.mkdir()
    taken = waiting[0].replace(claimed_folder / waiting[0].name)
    assert extractor.waiting() == []
    assert taken.is_file()
