"""The user's settings folder over the shipped defaults: merge, replace, save, migrate, reset."""

import json
import stat

import pytest

from anamnema import settings_files
from anamnema.continuity_config import continuity_policy
from anamnema.setup_config import SetupError

SHIPPED = "continuity.json"


def test_the_folder_follows_the_explicit_variable_then_xdg_then_home(monkeypatch, tmp_path):
    monkeypatch.setenv("ANAMNEMA_SETTINGS", str(tmp_path / "explicit"))
    assert settings_files.folder() == tmp_path / "explicit"
    monkeypatch.delenv("ANAMNEMA_SETTINGS")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert settings_files.folder() == tmp_path / "xdg" / "anamnema" / "settings"
    monkeypatch.delenv("XDG_CONFIG_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert settings_files.folder() == tmp_path / "home" / ".config" / "anamnema" / "settings"


def test_without_an_edit_the_shipped_default_is_in_effect():
    assert settings_files.text(SHIPPED) == settings_files.packaged_text(SHIPPED)
    assert settings_files.changes(SHIPPED) is None
    assert settings_files.source(SHIPPED) is None


def test_a_json_edit_holds_only_its_keys_and_merges_over_the_default(own_settings):
    default = json.loads(settings_files.packaged_text(SHIPPED))
    key = next(iter(default))
    saved = settings_files.save(SHIPPED, {"added": {"inner": 1}})
    assert saved == own_settings / SHIPPED
    assert stat.S_IMODE(saved.stat().st_mode) == settings_files.FILE_MODE
    assert json.loads(saved.read_text())["format"] == settings_files.FORMAT
    effective = json.loads(settings_files.text(SHIPPED))
    assert effective[key] == default[key]
    assert effective["added"] == {"inner": 1}
    assert settings_files.source(SHIPPED) == saved


def test_merging_joins_objects_and_replaces_everything_else():
    assert settings_files.merged({"a": {"b": 1, "c": 2}, "d": [1]}, {"a": {"c": 3}, "d": [2]}) == {
        "a": {"b": 1, "c": 3},
        "d": [2],
    }
    assert settings_files.merged(None, {"x": 1}) == {"x": 1}


def test_a_policy_reads_the_users_edit(own_settings):
    shipped = continuity_policy()
    settings_files.save(SHIPPED, {"temporary_prefix": ".changed-"})
    assert continuity_policy().temporary_prefix == ".changed-"
    assert shipped.temporary_prefix != ".changed-"


def test_a_text_edit_replaces_the_prompt_whole():
    settings_files.save("notes_prompt.txt", "my own prompt\n")
    assert settings_files.text("notes_prompt.txt") == "my own prompt\n"
    assert settings_files.changes("notes_prompt.txt") == "my own prompt\n"


@pytest.mark.parametrize(
    ("content", "message"),
    [("{not json", "not valid JSON"), ("[1, 2]", "must be a JSON object")],
)
def test_an_unreadable_json_edit_is_a_setup_error(own_settings, content, message):
    own_settings.mkdir()
    (own_settings / SHIPPED).write_text(content)
    with pytest.raises(SetupError, match=message):
        settings_files.text(SHIPPED)


def test_an_edit_that_is_not_a_file_is_a_setup_error(own_settings):
    (own_settings / SHIPPED).mkdir(parents=True)
    with pytest.raises(SetupError, match="cannot be read"):
        settings_files.changes(SHIPPED)


def test_a_missing_default_is_a_setup_error():
    with pytest.raises(SetupError, match="packaged setting"):
        settings_files.packaged_text("no-such-setting.json")


def test_a_newer_format_is_refused_and_an_older_one_converted(own_settings, monkeypatch):
    own_settings.mkdir()
    (own_settings / SHIPPED).write_text(json.dumps({"format": settings_files.FORMAT + 1}))
    with pytest.raises(SetupError, match="newer version"):
        settings_files.changes(SHIPPED)
    monkeypatch.setattr(settings_files, "FORMAT", 3)
    monkeypatch.setitem(
        settings_files.MIGRATIONS, SHIPPED, {1: lambda data: {"renamed": data["old"]}}
    )
    (own_settings / SHIPPED).write_text(json.dumps({"format": 1, "old": 5}))
    assert settings_files.changes(SHIPPED) == {"renamed": 5}


def test_a_failed_save_keeps_the_previous_edit(own_settings, monkeypatch):
    settings_files.save(SHIPPED, {"kept": 1})

    def interrupted(*_):
        raise OSError("fixture interruption before replace")

    monkeypatch.setattr("anamnema.settings_files.os.replace", interrupted)
    with pytest.raises(OSError, match="before replace"):
        settings_files.save(SHIPPED, {"kept": 2})
    assert settings_files.changes(SHIPPED) == {"kept": 1}
    assert [path.name for path in own_settings.iterdir()] == [SHIPPED]


def test_reset_of_a_whole_file_backs_it_up_and_restores_the_default(own_settings):
    assert settings_files.reset(SHIPPED) is None
    settings_files.save(SHIPPED, {"kept": 1})
    backup = settings_files.reset(SHIPPED)
    assert backup is not None
    assert backup.parent == own_settings / settings_files.BACKUPS
    assert json.loads(backup.read_text())["kept"] == 1
    assert settings_files.source(SHIPPED) is None


def test_reset_of_one_key_keeps_the_other_changes(own_settings):
    settings_files.save(SHIPPED, {"a": {"b": 1, "c": 2}, "d": 3})
    settings_files.reset(SHIPPED, "a.b")
    assert settings_files.changes(SHIPPED) == {"a": {"c": 2}, "d": 3}
    settings_files.reset(SHIPPED, "a.c")
    assert settings_files.changes(SHIPPED) == {"d": 3}
    settings_files.reset(SHIPPED, "missing.key")
    settings_files.reset(SHIPPED, "d.inner")
    assert settings_files.changes(SHIPPED) == {"d": 3}
    settings_files.reset(SHIPPED, "d")
    assert settings_files.source(SHIPPED) is None
    assert len(list((own_settings / settings_files.BACKUPS).iterdir())) == 5


def test_a_key_reset_of_a_prompt_is_refused():
    settings_files.save("notes_prompt.txt", "mine\n")
    with pytest.raises(SetupError, match="no keys"):
        settings_files.reset("notes_prompt.txt", "any")
