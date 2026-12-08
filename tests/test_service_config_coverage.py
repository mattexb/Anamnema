"""Service routes and access entries that collide, and a settings file that cannot load."""

import json
from pathlib import Path

import pytest

from anamnema.service_config import load_service
from anamnema.setup_config import SetupError


def settings_data() -> dict[str, object]:
    packaged = load_service()
    return json.loads(packaged.model_dump_json())


def write(tmp_path: Path, data: dict[str, object]) -> Path:
    path = tmp_path / "service.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_the_packaged_settings_load_and_a_valid_file_loads_too(tmp_path: Path) -> None:
    data = settings_data()
    data["access"] = [{"instance": "aurum", "entry": "memory", "field": "token"}]
    loaded = load_service(write(tmp_path, data))
    assert loaded.access[0].instance == "aurum"
    assert loaded.bind.port == 8095


def test_two_routes_on_one_path_are_refused(tmp_path: Path) -> None:
    data = settings_data()
    data["note_path"] = data["search_path"]
    duplicate_route_path = write(tmp_path, data)
    with pytest.raises(SetupError, match="invalid service configuration"):
        load_service(duplicate_route_path)


def test_one_instance_with_two_credentials_is_refused(tmp_path: Path) -> None:
    data = settings_data()
    data["access"] = [
        {"instance": "aurum", "entry": "one", "field": "token"},
        {"instance": "aurum", "entry": "two", "field": "token"},
    ]
    duplicate_credential_path = write(tmp_path, data)
    with pytest.raises(SetupError, match="invalid service configuration"):
        load_service(duplicate_credential_path)


def test_a_missing_or_garbled_file_is_a_setup_error(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match="invalid service configuration"):
        load_service(tmp_path / "absent.json")
    garbled = tmp_path / "garbled.json"
    garbled.write_text("{not json", encoding="utf-8")
    with pytest.raises(SetupError, match="OSError|ValidationError"):
        load_service(garbled)
