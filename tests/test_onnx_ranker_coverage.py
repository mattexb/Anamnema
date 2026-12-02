"""ONNX reranker failure paths with small synthetic models, never a downloaded one."""

import importlib
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from tokenizers import Tokenizer, models, pre_tokenizers

from anamnema import onnx_ranker
from anamnema.memory_models import MemoryInputError
from anamnema.onnx_ranker import ONNXRanker, load_onnx
from anamnema.setup_config import SetupError


def build(
    folder: Path,
    *,
    input_names: tuple[str, ...] = ("input_ids",),
    output: str = "sum",
    special: dict[str, Any] | None = None,
) -> ONNXRanker:
    """A tokenizer and a model whose logits are a function of the token ids."""
    tokenizer = Tokenizer(
        models.WordLevel({"[UNK]": 0, "[PAD]": 1, "question": 2, "one": 3, "two": 4}, "[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(folder / "tokenizer.json"))
    (folder / "special_tokens_map.json").write_text(
        json.dumps(special if special is not None else {"pad_token": "[PAD]"}), encoding="utf-8"
    )
    inputs = [helper.make_tensor_value_info(n, TensorProto.INT64, ["b", "t"]) for n in input_names]
    if output == "fixed":
        inputs = [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", 99])]
    outputs = [helper.make_tensor_value_info("logits", TensorProto.FLOAT, None)]
    cast = helper.make_node("Cast", [input_names[0]], ["floats"], to=TensorProto.FLOAT)
    axes = onnx.numpy_helper.from_array(np.array([1], dtype=np.int64), name="axes")
    zero = onnx.numpy_helper.from_array(np.array([[0.0]], dtype=np.float32), name="zero")
    nodes = [cast]
    if output == "raw":
        nodes.append(helper.make_node("Identity", ["floats"], ["logits"]))
    else:
        nodes.append(helper.make_node("ReduceSum", ["floats", "axes"], ["total"], keepdims=1))
        if output == "infinite":
            nodes.append(helper.make_node("Div", ["total", "zero"], ["logits"]))
        else:
            nodes.append(helper.make_node("Identity", ["total"], ["logits"]))
    graph = helper.make_graph(nodes, "synthetic-reranker", inputs, outputs, [axes, zero])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.save(model, str(folder / "model.onnx"))
    return ONNXRanker(folder, load_onnx().model_copy(update={"max_length": 8}))


def test_an_unreadable_onnx_configuration_is_a_setup_error(tmp_path: Path):
    with pytest.raises(SetupError, match="invalid ONNX configuration"):
        load_onnx(tmp_path / "absent.json")


def test_a_missing_inference_extra_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    real = importlib.import_module

    def without_runtime(name: str, package: str | None = None) -> ModuleType:
        if name == "onnxruntime":
            raise ImportError(name)
        return real(name, package)

    monkeypatch.setattr(onnx_ranker.importlib, "import_module", without_runtime)
    onnx_config = load_onnx()
    with pytest.raises(SetupError, match="requires the project's reranker extra"):
        ONNXRanker(tmp_path, onnx_config)


@pytest.mark.parametrize(
    "special", [{"pad_token": ""}, {"pad_token": {"content": ""}}, {"pad_token": "[MISSING]"}, {}]
)
def test_the_pad_token_must_exist_in_the_tokenizer(tmp_path: Path, special: dict[str, Any]):
    with pytest.raises(SetupError, match="initialization failed"):
        build(tmp_path, special=special)


def test_a_pad_token_given_as_an_object_is_read(tmp_path: Path):
    ranker = build(tmp_path, special={"pad_token": {"content": "[PAD]"}})
    assert ranker.scores("question", ["one"]) == [5.0]


def test_a_model_with_other_inputs_is_refused(tmp_path: Path):
    with pytest.raises(SetupError, match="initialization failed"):
        build(tmp_path, input_names=("pixels",))


def test_model_files_must_stay_inside_the_model_directory(tmp_path: Path):
    outside = tmp_path / "outside"
    outside.mkdir()
    inside = tmp_path / "models"
    inside.mkdir()
    build(outside)
    for name in ("tokenizer.json", "special_tokens_map.json", "model.onnx"):
        (inside / name).symlink_to(outside / name)
    onnx_config = load_onnx()
    with pytest.raises(SetupError, match=r"initialization failed \(SetupError\)"):
        ONNXRanker(inside, onnx_config)


def test_scores_refuse_empty_or_oversized_questions_and_documents(tmp_path: Path):
    ranker = build(tmp_path)
    limits = ranker.settings
    with pytest.raises(MemoryInputError, match="count violates"):
        ranker.scores("", ["one"])
    with pytest.raises(MemoryInputError, match="count violates"):
        ranker.scores("question", [])
    with pytest.raises(MemoryInputError, match="count violates"):
        ranker.scores("question", ["one"] * (limits.max_documents + 1))
    with pytest.raises(MemoryInputError, match="document violates"):
        ranker.scores("question", ["one", ""])
    with pytest.raises(MemoryInputError, match="document violates"):
        ranker.scores("question", ["x" * (limits.max_document_characters + 1)])


def test_a_model_that_does_not_return_one_logit_per_document_is_refused(tmp_path: Path):
    ranker = build(tmp_path, output="raw")
    with pytest.raises(SetupError, match="incompatible output shape"):
        ranker.scores("question", ["one", "two"])


def test_nonfinite_logits_are_refused(tmp_path: Path):
    ranker = build(tmp_path, output="infinite")
    with pytest.raises(SetupError, match="nonfinite logits"):
        ranker.scores("question", ["one"])


def test_a_runtime_failure_is_reported_without_its_details(tmp_path: Path):
    ranker = build(tmp_path, output="fixed")
    with pytest.raises(SetupError, match=r"CPU reranker inference failed \(\w+\)"):
        ranker.scores("question", ["one", "two"])


def test_a_query_that_alone_fills_the_token_limit_is_refused(tmp_path: Path):
    ranker = build(tmp_path)
    with pytest.raises(MemoryInputError, match="token limit"):
        ranker.scores("question " * 9, ["one"])
