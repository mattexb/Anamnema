"""Verify the installed console entry point agrees with this tree's manifest."""

import tomllib
from importlib.metadata import distribution
from pathlib import Path

if __name__ == "__main__":
    expected = tomllib.loads(Path("pyproject.toml").read_text())["project"]["scripts"]["anamnema"]
    installed = tuple(
        distribution("anamnema").entry_points.select(group="console_scripts", name="anamnema")
    )
    if len(installed) != 1 or installed[0].value != expected or not callable(installed[0].load()):
        raise SystemExit(
            "gate: installed anamnema launcher differs from pyproject.toml; sync the environment"
        )
