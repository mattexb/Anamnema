"""The ``secret-tool-store`` command: secrets go to the programs that need them, never to the
caller.

    secret-tool-store run --secret VAR=ENTRY:FIELD [--secret ...] -- COMMAND ...
    COMMAND | secret-tool-store store ENTRY:FIELD
    secret-tool-store store ENTRY:FIELD -- COMMAND ...
    secret-tool-store clear ENTRY:FIELD
    SECRET_TOOL_STORE_ITEM=ENTRY:FIELD secret-tool-store askpass   (or secret-tool-store-askpass)

The namespace is ``--namespace`` or ``SECRET_TOOL_STORE_NAMESPACE``. ``run`` passes the
command's own output and exit status through; ``store`` and ``clear`` print one JSON line that
names the item, never its value; ``askpass`` prints the value for programs that ask for a
password themselves (``sudo -A``, ``SSH_ASKPASS``). Errors go to stderr and exit 1.
"""

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TextIO

from secret_tool_store import SecretError, SecretStore

NAMESPACE_ENV = "SECRET_TOOL_STORE_NAMESPACE"
ITEM_ENV = "SECRET_TOOL_STORE_ITEM"
FAILED = 1

Command = Callable[..., subprocess.CompletedProcess[str]]


def item(spec: str) -> tuple[str, str]:
    """``ENTRY:FIELD`` split at the last colon, so an entry may itself hold colons.

    Raises:
        SecretError: When either part is missing.
    """
    entry, colon, field = spec.rpartition(":")
    if not colon or not entry or not field:
        raise SecretError(f"an item is ENTRY:FIELD, got {spec!r}")
    return entry, field


def secret_environment(
    store: SecretStore, secrets: Sequence[str], base: Mapping[str, str]
) -> dict[str, str]:
    """``base`` with each ``VAR=ENTRY:FIELD`` filled from the keyring.

    Raises:
        SecretError: When a spec is malformed or a secret cannot be read.
    """
    environment = dict(base)
    for spec in secrets:
        variable, equals, name = spec.partition("=")
        if not equals or not variable.isidentifier():
            raise SecretError(f"a secret is VAR=ENTRY:FIELD, got {spec!r}")
        environment[variable] = store.lookup(*item(name))
    return environment


# The program answers its askpass verb under this name too: SUDO_ASKPASS and SSH_ASKPASS name a
# path and pass it no arguments.
ASKPASS_PROGRAM = "secret-tool-store-askpass"

PARSER = argparse.ArgumentParser(prog="secret-tool-store", description=__doc__)
PARSER.add_argument("--namespace", help=f"the keyring namespace (default ${NAMESPACE_ENV})")
_VERBS = PARSER.add_subparsers(dest="verb", required=True)
_RUN = _VERBS.add_parser("run", help="run a command with secrets in its environment")
_RUN.add_argument("--secret", action="append", required=True, metavar="VAR=ENTRY:FIELD")
_STORE = _VERBS.add_parser("store", help="store what a command prints, or stdin")
_CLEAR = _VERBS.add_parser("clear", help="remove one secret")
for _verb in (_STORE, _CLEAR):
    _verb.add_argument("item", metavar="ENTRY:FIELD")
for _verb in (_RUN, _STORE):
    _verb.add_argument("command", nargs=argparse.REMAINDER, help="-- COMMAND ...")
_VERBS.add_parser("askpass", help=f"print the secret ${ITEM_ENV} names")


def main(
    argv: Sequence[str] | None = None,
    store: SecretStore | None = None,
    stdin: TextIO = sys.stdin,
    command: Command = subprocess.run,
) -> int:
    """Run one verb; the exit status."""
    if argv is None and Path(sys.argv[0]).name == ASKPASS_PROGRAM:
        argv = ["askpass"]
    args = PARSER.parse_args(argv)
    words: list[str] = getattr(args, "command", [])
    words = words[1:] if words[:1] == ["--"] else words
    try:
        namespace = args.namespace or os.environ.get(NAMESPACE_ENV, "")
        if store is None and not namespace:
            raise SecretError(f"name the namespace with --namespace or ${NAMESPACE_ENV}")
        keyring = store or SecretStore(namespace)
        if args.verb == "run":
            if not words:
                raise SecretError("give the command after --")
            environment = secret_environment(keyring, args.secret, os.environ)
            return command(words, env=environment, check=False).returncode
        if args.verb == "askpass":
            value = keyring.lookup(*item(os.environ.get(ITEM_ENV, "")))
            sys.stdout.write(value.rstrip("\n") + "\n")
            return 0
        entry, field = item(args.item)
        if args.verb == "clear":
            print(json.dumps({"cleared": args.item, "was_present": keyring.clear(entry, field)}))
            return 0
        if words:
            result = command(words, stdout=subprocess.PIPE, text=True, check=False)
            if result.returncode:
                raise SecretError(f"the command exited {result.returncode}; nothing was stored")
            value = result.stdout
        else:
            value = stdin.read()
        keyring.store(entry, field, value.removesuffix("\n"))
        print(json.dumps({"stored": args.item}))
    except (SecretError, OSError) as exc:
        print(f"secret-tool-store: {exc}", file=sys.stderr)
        return FAILED
    return 0
