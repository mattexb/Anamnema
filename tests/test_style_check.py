"""The gate's style check: no inline style, no raw value outside the design values, no class the
stylesheet does not define."""

import importlib.util
from pathlib import Path

TOOL = Path(__file__).parent.parent / "tools" / "style_check.py"
spec = importlib.util.spec_from_file_location("style_check", TOOL)
assert spec and spec.loader
style_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(style_check)

CSS = """/* values */
:root { --ink: #111111; --space: 1rem; }
.row { gap: var(--space); color: var(--ink); }
.ok { color: var(--ink); }
"""


def test_the_shipped_page_keeps_every_rule() -> None:
    assert style_check.check(TOOL.parent.parent) == []


def test_template_expressions_are_not_classes() -> None:
    text = '<a class="row{% if on %} ok{% endif %} {{ state }}">x</a>'
    assert style_check.template_classes(text) == {"row", "ok"}


def test_each_breach_is_named() -> None:
    css = CSS + ".bad { margin: 12px; color: #ff0000; background: rgb(1, 2, 3); }\n"
    templates = [
        ("good.html", '<p class="row ok">fine</p>'),
        ("inline.html", '<p style="color: red">no</p>'),
        ("block.html", "<style>p {}</style>"),
        ("unknown.html", '<p class="row made-up">no</p>'),
    ]
    assert style_check.findings(css, templates) == [
        "anamnema.css: raw value 12px",
        "anamnema.css: raw value #ff0000",
        "anamnema.css: raw value rgb(",
        "inline.html: inline style",
        "block.html: inline style",
        "unknown.html: class made-up is not defined",
    ]
