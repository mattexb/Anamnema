"""The settings page's style rules, checked by the gate.

No inline styling for any reason: a template holds no ``style`` attribute and no ``<style>`` block.
A colour or a length is written only among the design values in ``:root`` of the one stylesheet,
and everything else reads them through ``var(...)``. Every class a template uses is defined by a
rule of the stylesheet, so nothing is made up on the spot.
"""

import re
from collections.abc import Iterable
from pathlib import Path

PAGE = Path("src/anamnema/page")
STYLESHEET = PAGE / "static" / "anamnema.css"
TEMPLATES = PAGE / "templates"
INLINE = re.compile(r"\sstyle\s*=|<style\b", re.IGNORECASE)
CLASS_ATTRIBUTE = re.compile(r'\bclass="([^"]*)"')
JINJA = re.compile(r"\{[{%].*?[%}]\}")
DEFINED = re.compile(r"\.([A-Za-z][\w-]*)")
RAW = re.compile(r"#[0-9A-Fa-f]{3,8}\b|\b(?:rgb|rgba|hsl|hsla)\(|\b\d*\.?\d+(?:px|rem|em|pt)\b")
ROOT_BLOCK = re.compile(r":root\s*\{[^}]*\}")
COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)


def template_classes(text: str) -> set[str]:
    """The classes a template names; template expressions inside the attribute are skipped."""
    names: set[str] = set()
    for value in CLASS_ATTRIBUTE.findall(text):
        names.update(JINJA.sub(" ", value).split())
    return names


def findings(stylesheet: str, templates: Iterable[tuple[str, str]]) -> list[str]:
    """Every breach of the style rules, as ``where: what``."""
    found: list[str] = []
    css = COMMENT.sub("", stylesheet)
    outside = ROOT_BLOCK.sub("", css)
    found += [f"anamnema.css: raw value {match}" for match in RAW.findall(outside)]
    defined = set(DEFINED.findall(ROOT_BLOCK.sub("", css)))
    for name, text in templates:
        if INLINE.search(text):
            found.append(f"{name}: inline style")
        found += [
            f"{name}: class {c} is not defined" for c in sorted(template_classes(text) - defined)
        ]
    return found


def check(root: Path) -> list[str]:
    """The findings for the repository at ``root``."""
    templates = sorted((root / TEMPLATES).glob("*.html"))
    return findings(
        (root / STYLESHEET).read_text(encoding="utf-8"),
        [(path.name, path.read_text(encoding="utf-8")) for path in templates],
    )
