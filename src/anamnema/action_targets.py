"""What an action touches, read from its tool input without running anything.

Ported from the source project hooks_targets.py (7b8d1c9, alignment feature 4, 2026-11-28).

The activity concepts it names too: the target of a Read, Edit, Write or Bash call, its command
head and operands, its plain words, and what really runs through its wrappers.

Split out of ``hooks.py`` (2026-11-02), which had grown past the 1,000-line module limit.
"""

from __future__ import annotations

import os
import re
import shlex
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anamnema.concepts import WRITE_TOOLS, Vocabulary, command_heads, command_operators

FILE_KEYS = ("file_path", "notebook_path", "path")
END_OF_OPTIONS = "--"
PATH_TOKEN = re.compile(r"^[~/][\w.~/-]+$")
# Options of `docker exec` and `ssh` that take a value: the token after them is not the target.
DOCKER_VALUE_OPTIONS = frozenset({"-e", "--env", "-u", "--user", "-w", "--workdir"})
SSH_VALUE_OPTIONS = frozenset({"-i", "-o", "-p", "-l", "-F", "-J", "-L", "-R", "-D"})
# Options before a subcommand that take a value (git -C dir, docker compose --project-directory
# dir, env -C dir): skipped with their value when reading a command's head.
VALUE_OPTIONS = frozenset(
    {
        "-C",
        "-c",
        "--project-directory",
        "-f",
        "--file",
        "-p",
        "--project-name",
        "--env-file",
        "-H",
        "--host",
        "--context",
        "-u",
        "-S",
    }
)
SEPARATOR_WRAPPERS = frozenset({"sudo", "timeout", "nice", "uv"})
# Options whose value is prose about the action, not what it touches: a note check's reason or
# rewrite names old subjects and fired five unrelated concepts on 2026-11-27.
MESSAGE_OPTIONS = frozenset(
    {
        "-m",
        "--message",
        "--title",
        "--body",
        "--reason",
        "--rewrite",
        "--text",
    }
)
SUBCOMMAND = re.compile(r"^[a-z][a-z0-9-]*$")
HEAD_WORDS = 3
SCRATCH_PREFIXES = (str(Path(tempfile.gettempdir())) + "/",)
# Lesson-delivery fix M2 (2026-11-27): wrappers are recognised, not stripped. Each one says what
# it changes about the run: the folder (cd, env -C, uv --project, npm --prefix, git -C), the user
# (sudo), or nothing but how it is run (timeout, nice, nohup).
CHANGE_FOLDER = frozenset({"cd", "pushd"})
FOLDER_OPTIONS = {
    "env": frozenset({"-C", "--chdir"}),
    "uv": frozenset({"--project", "--directory"}),
    "npm": frozenset({"--prefix"}),
    "npx": frozenset({"--prefix"}),
    "git": frozenset({"-C"}),
}
SUDO_VALUE_OPTIONS = frozenset(
    {
        "-u",
        "--user",
        "-g",
        "--group",
        "-C",
        "-D",
        "--chdir",
        "-h",
        "--host",
    }
)
UV_RUN_VALUE_OPTIONS = frozenset(
    {
        "--with",
        "--with-requirements",
        "--python",
        "-p",
        "--project",
        "--directory",
        "--env-file",
        "--extra",  # 2026-11-28: uv run --extra reranker pytest read "reranker" as the program
        "--group",
        "--only-group",
        "--package",
        "--index",
    }
)
PLAIN_WRAPPERS = frozenset({"nohup", "time", "stdbuf", "nice", "timeout"})
WRAPPER_VALUE_OPTIONS = frozenset({"-n", "--adjustment", "-s", "--signal", "-k", "--kill-after"})
CONTROL = frozenset({"&&", "||", ";", "|", "&", ";;", "|&"})
SHELLS = frozenset({"bash", "sh", "zsh"})
ASSIGNMENT = re.compile(r"^[A-Za-z_]\w*=")
HERE_DOC = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?")


@dataclass(frozen=True)
class Target:
    """What an action touches, read from its tool input without running anything."""

    operation: str
    description: str = ""
    head: str = ""
    file: str = ""
    repository: str = ""
    container: str = ""
    host: str = ""
    command: str = ""
    # What really runs, read through its wrappers (M2): the program and its arguments, the folder
    # it runs in, the user it runs as ("" for the session's own) and the call's background flag.
    program: tuple[str, ...] = ()
    folder: str = ""
    user: str = ""
    background: bool = False

    def key(self) -> str:
        """Repeats are the same operation on the same thing."""
        thing = self.file or self.container or self.host or self.head
        return "|".join([self.operation, self.repository, thing])

    def query(self, command_characters: int) -> str:
        """The action in words: its own description, or the command when it has none."""
        words = self.description or self.command[:command_characters]
        parts = [words, self.operation, self.head, self.repository, Path(self.file).name]
        parts += [self.container, self.host]
        return " ".join(part for part in parts if part)


def action_concepts(vocabulary: Vocabulary, action: dict[str, Any]) -> set[str]:
    """The concepts an action reaches, as the pre-tool hook decides it.

    Its words, the file it edits, and the shell control operators its command uses. ``action``
    holds ``tool`` and the tool input fields (``command``, ``file``, ``description``); the guard
    of a proposed concept runs its examples through this same path.
    """
    tool = str(action.get("tool") or "")
    tool_input = {
        "command": action.get("command") or "",
        "description": action.get("description") or "",
        "file_path": action.get("file") or "",
    }
    target = target_of(tool, tool_input, None)
    operators = command_operators(target.command) if tool == "Bash" else frozenset[str]()
    heads = command_heads(target.command) if tool == "Bash" else frozenset[str]()
    return vocabulary.of_action(tool, plain_words(target), target.file, operators, heads)


def target_of(tool: str, tool_input: dict[str, Any], cwd: object) -> Target:
    """What an action touches; a command is parsed, never run."""
    if tool == "Bash":
        return _command_target(tool_input, cwd)
    operation = "write" if tool in WRITE_TOOLS else "read"
    path = next((str(tool_input[k]) for k in FILE_KEYS if tool_input.get(k)), "")
    place = path or str(cwd or "")
    repository = _repository(_home_path(place)) if place else None
    return Target(
        operation=operation,
        description=str(tool_input.get("description") or ""),
        file=path,
        repository=repository or "",
    )


def _command_target(tool_input: dict[str, Any], cwd: object) -> Target:
    command = str(tool_input.get("command") or "")
    tokens = _tokens(command)
    paths = [token for token in tokens if PATH_TOKEN.match(token)]
    local = next((p for p in paths if _repository(_home_path(p))), "")
    repository = _repository(_home_path(local)) if local else None
    if repository is None and cwd:
        repository = _repository(Path(str(cwd)))
    program, folder, user = run_context(command, str(cwd or ""))
    return Target(
        operation="run",
        description=str(tool_input.get("description") or ""),
        head=" ".join(_head(tokens)),
        file=local,
        repository=repository or "",
        container=_after(tokens, ("docker", "exec"), DOCKER_VALUE_OPTIONS),
        host=_after(tokens, ("ssh",), SSH_VALUE_OPTIONS).rpartition("@")[2],
        command=command,
        program=program,
        folder=folder,
        user=user,
        background=bool(tool_input.get("run_in_background")),
    )


def run_context(command: str, cwd: str) -> tuple[tuple[str, ...], str, str]:
    """The program a command really runs, the folder it runs in and the user it runs as.

    Leading `cd X &&` parts move the folder; the first other part is the command, read through
    its wrappers (env, sudo, uv run, timeout, nice, nohup), each keeping what
    it changes. A command that cannot be parsed gives no program, never an error.

    Args:
        command: The Bash command as the tool call holds it.
        cwd: The session's working folder, the start for relative folders.

    Returns:
        (program and arguments, folder, user); user is "" when the session's own user runs it.
    """
    folder = cwd
    for part in _parts(command):
        if Path(part[0]).name in CHANGE_FOLDER:
            folder = _resolve(part[1] if len(part) > 1 else "~", folder)
            continue
        program, folder, user = _peel(part, folder)
        if not program:
            continue
        name = Path(program[0]).name
        if name in SHELLS and "-c" in program[1:-1]:
            inner, folder, inner_user = run_context(program[program.index("-c") + 1], folder)
            return inner, folder, inner_user or user
        return tuple(program), folder, user
    return (), folder, ""


def _parts(command: str) -> list[list[str]]:
    """The command split at its control operators (&&, ;, |, &), quotes respected.

    Each line is its own command, except where a quote spans lines; a here-document's body is not
    part of the command line. A command whose quotes never close (the archive cuts long calls) is
    split at whitespace instead, so its program is still read.
    """
    parts: list[list[str]] = []
    pending = ""
    for line in _without_here_bodies(command.split("\n")):
        pending = f"{pending}\n{line}" if pending else line
        tokens = _lex(pending)
        if tokens is None:
            continue
        parts += _split_at_control(tokens)
        pending = ""
    if pending:
        parts += _split_at_control(pending.split())
    return [part for part in parts if part]


def _lex(text: str) -> list[str] | None:
    """Shell tokens of a text, control operators as their own tokens; None if a quote is open."""
    lexer = shlex.shlex(text, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        return list(lexer)
    except ValueError:
        return None


def _split_at_control(tokens: list[str]) -> list[list[str]]:
    parts: list[list[str]] = [[]]
    for token in tokens:
        if token in CONTROL:
            parts.append([])
        else:
            parts[-1].append(token)
    return parts


def _without_here_bodies(lines: list[str]) -> list[str]:
    """The command's lines without here-document bodies; each line is its own command."""
    kept: list[str] = []
    ending = ""
    for line in lines:
        if ending:
            ending = "" if line.strip() == ending else ending
            continue
        kept.append(line)
        found = HERE_DOC.search(line)
        if found:
            ending = found.group(1)
    return kept


def _resolve(path: str, folder: str) -> str:
    """A folder named in a command, absolute: ~ expanded, relative to the current folder."""
    expanded = os.path.expanduser(path)
    joined = expanded if os.path.isabs(expanded) or not folder else os.path.join(folder, expanded)
    return os.path.normpath(joined)


def _peel(tokens: list[str], folder: str) -> tuple[list[str], str, str]:
    """Read through the wrappers at the front of one command part, keeping what each changes."""
    user = ""
    while tokens:
        name = Path(tokens[0]).name
        if ASSIGNMENT.match(tokens[0]):
            tokens = tokens[1:]
        elif name == "env":
            tokens, folder = _skip_options(
                tokens, folder, FOLDER_OPTIONS["env"], VALUE_OPTIONS, assignments=True
            )
        elif name == "sudo":
            user = _sudo_user(tokens)
            tokens, _ = _skip_options(tokens, folder, frozenset(), SUDO_VALUE_OPTIONS)
        elif name in PLAIN_WRAPPERS:
            tokens = _after_plain_wrapper(tokens, folder, name)
        elif name in SEPARATOR_WRAPPERS and "--" in tokens:
            tokens = tokens[tokens.index("--") + 1 :]
        elif name == "uv" and "run" in tokens:
            tokens, folder = _after_uv_run(tokens, folder)
        else:
            break
    if tokens and Path(tokens[0]).name in FOLDER_OPTIONS:
        folder = _option_folder(tokens, folder, FOLDER_OPTIONS[Path(tokens[0]).name])
    return tokens, folder, user


def _after_plain_wrapper(tokens: list[str], folder: str, name: str) -> list[str]:
    """The command after a wrapper that only takes options; timeout also takes a duration."""
    tokens, _ = _skip_options(tokens, folder, frozenset(), WRAPPER_VALUE_OPTIONS)
    if name == "timeout" and tokens:
        tokens = tokens[1:]
    return tokens


def _after_uv_run(tokens: list[str], folder: str) -> tuple[list[str], str]:
    """The command after `uv ... run ...`, and the folder uv's own option moved it to."""
    before = tokens[: tokens.index("run")]
    _, folder = _skip_options(before, folder, FOLDER_OPTIONS["uv"], UV_RUN_VALUE_OPTIONS)
    tokens, _ = _skip_options(
        tokens[tokens.index("run") :], folder, frozenset(), UV_RUN_VALUE_OPTIONS
    )
    return tokens, folder


def _skip_options(
    tokens: list[str],
    folder: str,
    folder_options: frozenset[str],
    value_options: frozenset[str],
    assignments: bool = False,
) -> tuple[list[str], str]:
    """Drop the wrapper word and its options (and their values), noting a folder option."""
    index = 1
    while index < len(tokens):
        token = tokens[index]
        if token == END_OF_OPTIONS:
            index += 1
            break
        if token in folder_options and index + 1 < len(tokens):
            folder = _resolve(tokens[index + 1], folder)
            index += 2
        elif token.startswith("-"):
            index += 2 if token in value_options else 1
        elif assignments and "=" in token:
            index += 1
        else:
            break
    return tokens[index:], folder


def _sudo_user(tokens: list[str]) -> str:
    """The user sudo runs as: its -u value, or root."""
    for index, token in enumerate(tokens[:-1]):
        if token in ("-u", "--user"):
            return tokens[index + 1]
    return "root"


def _option_folder(tokens: list[str], folder: str, options: frozenset[str]) -> str:
    """The folder a program's own option moves it to (git -C, npm --prefix), or the current one."""
    for index, token in enumerate(tokens[:-1]):
        if token in options:
            return _resolve(tokens[index + 1], folder)
    return folder


def _tokens(command: str) -> list[str]:
    try:
        return shlex.split(command)
    except ValueError:
        return command.split()


def _head(tokens: list[str]) -> list[str]:
    """The program and up to two subcommands, options skipped: `docker compose up`, `git commit`.

    A wrapper's own arguments are skipped too: after `--` (`sudo -u svc -- docker ...`)
    and after `env`'s options and assignments, the wrapped program is the one that counts.
    """
    tokens = _unwrapped(tokens)
    if not tokens:
        return []
    head = [Path(tokens[0]).name]
    index = 1
    while index < len(tokens) and len(head) < HEAD_WORDS:
        token = tokens[index]
        if token.startswith("-"):
            index += 2 if token in VALUE_OPTIONS else 1
            continue
        if not SUBCOMMAND.match(token):
            break
        head.append(token)
        index += 1
    return head


def _unwrapped(tokens: list[str]) -> list[str]:
    """The wrapped command of `wrapper ... -- command` or `env [options] [NAME=value] command`."""
    if tokens and Path(tokens[0]).name in SEPARATOR_WRAPPERS and "--" in tokens:
        return tokens[tokens.index("--") + 1 :]
    if tokens and Path(tokens[0]).name == "env":
        index = 1
        while index < len(tokens) and (tokens[index].startswith("-") or "=" in tokens[index]):
            index += 2 if tokens[index] in VALUE_OPTIONS else 1
        return tokens[index:]
    return tokens


def plain_words(target: Target) -> str:
    """What an action names, for exact matching.

    Its description, its command's head and its operands, without message text (the value of -m
    and the like) or scratch-file paths, which name nothing the action does (pilot 2026-10-26:
    battery words in a commit message). A quoted remote command (ssh, a remote sudo wrapper) is
    part of the action and is kept.
    """
    tokens = _tokens(target.command)
    kept: list[str] = []
    skip = False
    for token in tokens:
        if skip:
            skip = False
            continue
        if token in MESSAGE_OPTIONS:
            skip = True
            continue
        if token.startswith(SCRATCH_PREFIXES):
            continue
        kept.append(token)
    file = "" if target.file.startswith(SCRATCH_PREFIXES) else target.file
    return " ".join([target.description, target.head, *kept, file]).lower()


def _after(tokens: list[str], prefix: tuple[str, ...], value_options: frozenset[str]) -> str:
    """The first operand after a command prefix, skipping its options and their values."""
    for start in range(len(tokens) - len(prefix) + 1):
        if tuple(Path(t).name for t in tokens[start : start + len(prefix)]) != prefix:
            continue
        index = start + len(prefix)
        while index < len(tokens) and tokens[index].startswith("-"):
            index += 2 if tokens[index] in value_options else 1
        return tokens[index] if index < len(tokens) else ""
    return ""


def _home_path(text: str) -> Path:
    """The path with ``~`` expanded; ``~name`` of no known user stays as written.

    Path.expanduser raises for such a path (2026-11-28: a recorded command with ``~x`` stopped the
    concept export, and the hook would have failed the same way on it).
    """
    try:
        return Path(text).expanduser()
    except RuntimeError:
        return Path(text)


def _repository(path: Path) -> str | None:
    """The name of the repository holding a path (the nearest folder with ``.git``)."""
    for folder in [path, *path.parents]:
        if (folder / ".git").exists():
            return folder.name
    return None


def only_reads(
    tool: str,
    command: str | None,
    read_tools: tuple[str, ...],
    read_commands: tuple[str, ...],
    write_words: tuple[str, ...],
) -> bool:
    """Whether an action changes nothing.

    A lesson belongs before a change, not before a read (noise search row 2, 2026-11-07). By side
    effect, not by tool: a Bash command reads only when every part starts with a known reading
    command, with no redirect and no writing word; what cannot be parsed or is unknown counts as
    a change, so its lesson still comes.
    """
    if tool in read_tools:
        return True
    if not command:
        return False
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        return False
    parts: list[list[str]] = [[]]
    for token in tokens:
        if set(token) <= set("();<>|&"):
            if ">" in token or "<" in token or "(" in token or ")" in token:
                return False
            parts.append([])
        else:
            parts[-1].append(token)
    if any(word in write_words for word in tokens):
        return False
    return all(
        any(part[: len(known.split())] == known.split() for known in read_commands)
        for part in parts
        if part
    )


MODULE_RUNNERS = ("python", "python3")


def runs(program: tuple[str, ...] | list[str], word: str) -> bool:
    """Whether the run starts with ``word`` (one or more tokens), never inside its arguments.

    The start is the program itself, or what ``python -m`` or ``python3 <script>`` runs. A word
    anywhere in the line made a ``grep`` for "pytest" and a ``--reason`` naming ``./check`` look
    like gate runs (2026-11-28). The first token compares by file name (``/k/check`` is ``check``).
    """
    tokens = [token.lower() for token in program]
    heads = [tokens]
    if tokens and Path(tokens[0]).name in MODULE_RUNNERS:
        index = 1  # python's own switches (-B, -u, -O) come before what it runs
        while (
            index < len(tokens)
            and tokens[index] not in ("-m", "-c")
            and tokens[index].startswith("-")
        ):
            index += 1
        if index < len(tokens) and tokens[index] == "-m":
            heads.append(tokens[index + 1 :])
        elif index < len(tokens) and tokens[index] != "-c":
            heads.append(tokens[index:])
    parts = word.lower().split()
    return bool(parts) and any(
        len(head) >= len(parts)
        and Path(head[0]).name == Path(parts[0]).name
        and head[1 : len(parts)] == parts[1:]
        for head in heads
    )
