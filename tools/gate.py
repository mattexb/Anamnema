"""The full gate kin-commit runs at every integration: the CONTRIBUTING.md checks, in order.

It stops at the first failing check and exits with its code, so a red gate leaves the line
where it was (git-lines.json, integration.gate).
"""

import sys

from anamnema import process_start

CHECKS = (
    ("ruff", "check", "src", "tests"),
    ("ruff", "format", "--check", "src", "tests"),
    ("pyright",),
    ("pytest", "--cov=anamnema", "--cov-report=term-missing", "-q"),
)


def main() -> int:
    """Run every check through the project's environment; the first failure ends the gate."""
    for check in CHECKS:
        command = ["uv", "run", "--no-sync", *check]
        print("gate:", " ".join(command), flush=True)
        code = process_start.run(command, check=False).returncode
        if code:
            print(f"gate: failed at {check[0]} (exit {code})", flush=True)
            return code
    print("gate: passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
