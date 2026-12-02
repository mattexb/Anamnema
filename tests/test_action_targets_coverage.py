"""What an action touches, read through wrappers, quotes and here-documents."""

import tempfile
from pathlib import Path

from anamnema.action_targets import Target, only_reads, plain_words, run_context, target_of

READ_COMMANDS = ("ls", "git status", "cat")
WRITE_WORDS = ("rm", "mv")


def test_a_target_in_words_is_its_description_or_its_command() -> None:
    described = Target(
        operation="run",
        description="list the rack",
        command="ls /srv",
        head="ls",
        file="/srv/rack.txt",
        container="web",
        host="europa",
    )
    assert described.query(40) == "list the rack run ls rack.txt web europa"
    bare = Target(operation="run", command="docker compose up -d --build", head="docker compose up")
    assert bare.query(14) == "docker compose run docker compose up"


def test_a_cd_without_a_folder_goes_home_and_the_next_part_runs_there() -> None:
    program, folder, user = run_context("cd && ls -la", "/work")
    assert (program, folder, user) == (("ls", "-la"), str(Path.home()), "")


def test_a_command_of_only_a_folder_change_runs_nothing() -> None:
    assert run_context("cd /srv", "/work") == ((), "/srv", "")


def test_a_command_with_no_parts_runs_nothing() -> None:
    assert run_context("", "/work") == ((), "/work", "")


def test_a_wrapper_that_leaves_nothing_is_skipped() -> None:
    program, folder, _ = run_context("FOO=1 && cd /srv && ls", "/work")
    assert (program, folder) == (("ls",), "/srv")


def test_a_quote_that_spans_lines_is_one_command() -> None:
    command = "git commit -m 'first line\nsecond line' && ls"
    program, _, _ = run_context(command, "/work")
    assert program == ("git", "commit", "-m", "first line\nsecond line")


def test_a_cut_command_with_an_open_quote_is_still_read_at_whitespace() -> None:
    program, _, _ = run_context("grep -r 'never closed", "/work")
    assert program == ("grep", "-r", "'never", "closed")


def test_a_here_document_body_is_not_part_of_the_command() -> None:
    assert run_context("cat <<EOF\nrm -rf /\nEOF\nls /srv", "/work")[0] == ("cat", "<<", "EOF")
    assert run_context("cat <<'END'\nfirst\nstill body\nEND", "/work")[0] == ("cat", "<<", "END")


def test_a_variable_assignment_before_the_program_is_skipped() -> None:
    assert run_context("A=1 B=2 make test", "/work")[0] == ("make", "test")


def test_plain_wrappers_are_peeled_and_timeout_drops_its_duration() -> None:
    assert run_context("nohup -- ls", "/w")[0] == ("ls",)
    assert run_context("nice -n 5 make", "/w")[0] == ("make",)
    assert run_context("timeout 30 pytest -q", "/w")[0] == ("pytest", "-q")
    assert run_context("timeout --signal TERM 30 pytest", "/w")[0] == ("pytest",)


def test_a_separator_wrapper_without_options_is_peeled_at_the_separator() -> None:
    assert run_context("uv -- ls /srv", "/w")[0] == ("ls", "/srv")


def test_sudo_without_a_user_runs_as_root_and_with_one_as_that_user() -> None:
    assert run_context("sudo systemctl restart web", "/w") == (
        ("systemctl", "restart", "web"),
        "/w",
        "root",
    )
    assert run_context("sudo -u svc ls", "/w")[2] == "svc"


def test_a_shell_c_command_runs_what_it_wraps_with_the_outer_user() -> None:
    program, folder, user = run_context("sudo bash -c 'cd /srv && ls -l'", "/w")
    assert (program, folder, user) == (("ls", "-l"), "/srv", "root")
    inner = run_context("sudo -u a bash -c 'sudo -u b ls'", "/w")
    assert inner[2] == "b"


def test_a_folder_option_moves_the_run() -> None:
    assert run_context("env -C /srv FOO=1 make", "/w") == (("make",), "/srv", "")
    assert run_context("git -C /srv status", "/w")[1] == "/srv"
    assert run_context("uv --project /srv run pytest -q", "/w") == (("pytest", "-q"), "/srv", "")
    assert run_context("npm run build", "/w")[1] == "/w"


def test_a_command_that_cannot_be_split_still_has_a_head_and_a_container() -> None:
    target = target_of("Bash", {"command": "docker exec -u root web ls 'oops"}, None)
    assert target.head == "docker exec web"
    assert target.container == "web"
    assert target.operation == "run"


def test_a_home_path_of_an_unknown_user_is_kept_as_written(tmp_path: Path) -> None:
    command = "cat ~no-such-user-here/notes.txt"
    target = target_of("Bash", {"command": command}, str(tmp_path))
    assert target.file == ""
    assert target.repository == ""
    read = target_of("Read", {"file_path": "~no-such-user-here/notes.txt"}, None)
    assert read.operation == "read"
    assert read.file == "~no-such-user-here/notes.txt"


def test_plain_words_drop_message_values_and_scratch_files() -> None:
    scratch = str(Path(tempfile.gettempdir()) / "scratch.txt")
    target = Target(
        operation="run",
        description="Commit",
        head="git commit",
        command=f"git commit -m 'battery words' {scratch} notes.md",
        file=scratch,
    )
    assert plain_words(target) == "commit git commit git commit notes.md "


def test_only_reads_accepts_a_read_tool_and_a_listing() -> None:
    assert only_reads("Read", None, ("Read",), READ_COMMANDS, WRITE_WORDS)
    assert only_reads("Bash", "ls -la | cat; git status", ("Read",), READ_COMMANDS, WRITE_WORDS)


def test_only_reads_refuses_an_empty_command() -> None:
    assert not only_reads("Bash", "", ("Read",), READ_COMMANDS, WRITE_WORDS)
    assert not only_reads("Bash", None, ("Read",), READ_COMMANDS, WRITE_WORDS)


def test_only_reads_refuses_what_cannot_be_parsed() -> None:
    assert not only_reads("Bash", "cat 'open", ("Read",), READ_COMMANDS, WRITE_WORDS)


def test_only_reads_refuses_redirects_and_subshells() -> None:
    for command in ("cat a > b", "cat < a", "cat $(ls)", "ls (x)"):
        assert not only_reads("Bash", command, ("Read",), READ_COMMANDS, WRITE_WORDS)


def test_only_reads_refuses_a_writing_word_and_an_unknown_command() -> None:
    assert not only_reads("Bash", "ls rm", ("Read",), READ_COMMANDS, WRITE_WORDS)
    assert not only_reads("Bash", "ls && make", ("Read",), READ_COMMANDS, WRITE_WORDS)


def test_a_wrapper_with_nothing_after_its_separator_has_no_head() -> None:
    target = target_of("Bash", {"command": "sudo --"}, None)
    assert target.head == ""
    assert target.operation == "run"
