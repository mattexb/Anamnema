"""The gate's layers check: forwarders, one-caller helpers and one-importer modules, ratcheted."""

import importlib.util
import json
from pathlib import Path

import pytest

TOOL = Path(__file__).parent.parent / "tools" / "layers.py"
spec = importlib.util.spec_from_file_location("layers", TOOL)
assert spec and spec.loader
layers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layers)

FORWARDER = '''
def forward(x):
    """Only passes the call on."""
    return work(x)


def work(x):
    total = x + 1
    return total


def used_once():
    return 1


def caller():
    work(used_once())
'''


def _tree(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def test_the_repository_keeps_its_baseline() -> None:
    assert layers.check(TOOL.parent.parent) == []


def test_each_rule_is_counted(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {
            "src/pkg/__init__.py": "",
            "src/pkg/core.py": FORWARDER,
            "src/pkg/only.py": "VALUE = 1\n",
            "src/pkg/user.py": "from pkg.only import VALUE\nfrom pkg import core\n",
            "src/pkg/__main__.py": "from pkg import user\n",
            "src/pkg/broken.py": "def (:\n",
            "tests/test_core.py": "import pkg.core\n",
        },
    )
    counts = layers.measure(root)
    assert counts["src/pkg/core.py::pass-through"] == 2
    assert counts["src/pkg/core.py::single-caller"] == 1
    assert counts["src/pkg/only.py::one-importer"] == 1
    assert counts["src/pkg/user.py::one-importer"] == 1
    assert "src/pkg/__main__.py::one-importer" not in counts


def test_a_decorated_function_or_a_longer_body_is_not_a_forwarder(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {
            "src/a.py": "@dec\ndef f():\n    return g()\n\n\ndef h():\n    x = g()\n    return x\n",
        },
    )
    assert not any(key.endswith("pass-through") for key in layers.measure(root))


def test_new_layers_and_unrecorded_improvements_both_stop_the_gate(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"src/a.py": "def f():\n    return g()\n", "tools/x.py": ""})
    assert layers.check(root) == [
        "no baseline at tools/layers_baseline.json; run python tools/layers.py --write once"
    ]
    assert layers.write(root) == 1
    assert layers.check(root) == []
    (root / "src/a.py").write_text("def f():\n    return g()\n\n\ndef k():\n    return g()\n")
    assert layers.check(root) == ["WORSE  src/a.py::pass-through: 2, was 1"]
    (root / "src/a.py").write_text("X = 1\n")
    assert layers.check(root) == ["BETTER src/a.py::pass-through: 1 -> 0"]


@pytest.mark.parametrize(("argv", "code"), [([], 0), (["--write"], 0)])
def test_the_command_checks_or_writes(tmp_path: Path, monkeypatch, capsys, argv, code) -> None:
    _tree(tmp_path, {"src/a.py": "X = 1\n", "tools/x.py": ""})
    (tmp_path / "tools/layers_baseline.json").write_text("{}\n")
    monkeypatch.chdir(tmp_path)
    assert layers.main(argv) == code
    if argv:
        assert "baseline written" in capsys.readouterr().out
        assert json.loads((tmp_path / "tools/layers_baseline.json").read_text()) == {}


def test_a_failing_check_prints_its_lines(tmp_path: Path, monkeypatch, capsys) -> None:
    _tree(tmp_path, {"src/a.py": "def f():\n    return g()\n", "tools/x.py": ""})
    (tmp_path / "tools/layers_baseline.json").write_text("{}\n")
    monkeypatch.chdir(tmp_path)
    assert layers.main([]) == 1
    assert "WORSE  src/a.py::pass-through" in capsys.readouterr().out
