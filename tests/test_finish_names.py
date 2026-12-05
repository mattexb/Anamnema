"""The finishing chain answers to its 0.2.0 names too, so an installed timer and old files work."""

import json

from test_installation import installation as installation
from test_runtime_install import installer as installer

from anamnema import cli
from anamnema.install_profile import InstallProfile
from anamnema.recall_hook import RecallDeployment


def test_a_profile_written_for_0_2_0_still_names_the_chain_file(installation, tmp_path):
    data = installation.profile.model_dump(mode="json")
    data["nightly_file"] = data.pop("finish_file")
    data.pop("finish_policy_file", None)
    data["nightly_policy_file"] = str(tmp_path / "timer.json")
    profile = InstallProfile.model_validate_json(json.dumps(data))
    assert profile.finish_file == installation.profile.finish_file
    assert profile.finish_policy_file == tmp_path / "timer.json"


def test_the_old_command_and_option_still_run_the_chain(tmp_path):
    config = tmp_path / "finish.json"
    for argv in (["finish", "--finish-config"], ["nightly", "--nightly-config"]):
        args = cli._parser().parse_args([*argv, str(config)])
        assert args.finish_config == config


def test_a_recall_deployment_written_for_0_2_0_still_names_its_chain_file(tmp_path):
    old = {
        "instance": "main",
        "cwd": str(tmp_path),
        "config": str(tmp_path / "setup.json"),
        "nightly_config": str(tmp_path / "nightly.json"),
    }
    assert RecallDeployment.model_validate_json(json.dumps(old)).finish_config == (
        tmp_path / "nightly.json"
    )
