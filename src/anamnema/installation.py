"""First logged-in-user installation, reusing each component's ownership/recovery boundary."""

import http.client
import os
import platform
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from anamnema import home_folders, settings_files
from anamnema.action_hook import action_binding, action_hook_policy
from anamnema.archive_models import digest
from anamnema.batch_input import input_digest
from anamnema.batch_journal import BatchJournal
from anamnema.batch_models import BatchPlan, Metrics, batch_policy
from anamnema.batch_runner import BatchRunner
from anamnema.briefing_refresh import RefreshDeployment
from anamnema.capture_install import capture_installation
from anamnema.capture_queue_config import capture_deployment, capture_queue_policy
from anamnema.claude_install import (
    ClaudeHookInstaller,
    ContinuityHooks,
    claude_hook_policy,
    continuity_bindings,
)
from anamnema.continuity_config import continuity_config
from anamnema.database_install import DatabaseInstaller, DatabaseTargets, database_policy
from anamnema.finish_names import PROFILE_NAMES, RECALL_NAMES, pending, rewrite
from anamnema.finishing import finishing_config
from anamnema.finishing_install import FinishingInstaller, finishing_timer_policy, render_finishing
from anamnema.graph_store import connect_graph
from anamnema.hook_merge import HookBinding, read_rule
from anamnema.install_profile import InstallProfile, install_profile
from anamnema.judge_config import judge_deployment
from anamnema.memory_config import load_memory
from anamnema.native_commands import NativeProbe, NativeRunner
from anamnema.package_ledger import AptHistory
from anamnema.readiness import ServiceNotReady, wait_ready
from anamnema.recall_hook import recall_binding, recall_deployment, recall_policy
from anamnema.result_hook import result_bindings, result_hook_policy
from anamnema.runtime_install import RuntimeInstaller
from anamnema.service_config import load_service
from anamnema.setup_config import SetupError
from anamnema.snapshot_policy import producer_policy, worker_config
from anamnema.turn_review import display_binding, review_binding, turn_review_policy
from anamnema.user_services import UserServiceInstaller
from anamnema.web_capture import web_capture_binding, web_capture_policy, web_kick_binding
from anamnema.web_extract import web_extract_policy
from anamnema.window_hook import window_binding, window_hook_policy
from anamnema.worker_unit import WorkerUnit, worker_unit_policy


class NativeInstaller:
    """A failed stage retains its journal and stops dependent stages; no data rollback."""

    def __init__(
        self, profile: InstallProfile, profile_path: Path, *, migrate: bool = False
    ) -> None:
        if not profile_path.is_absolute():
            raise SetupError("installation profile path must be absolute")
        if platform.system() != "Linux":
            raise SetupError("native installation is supported on Debian 13 Linux only")
        self.profile, self.profile_path = profile, profile_path
        self.runner = NativeRunner(profile.runtime.runtime.cwd, profile.native_commands)
        self.runtime = RuntimeInstaller(profile.runtime, self.runner)
        self.setup, self.archive = self.runtime.setup, self.runtime.archive
        self.memory = load_memory(profile.memory_file)
        self.service = load_service(profile.memory_service_file)
        targets = DatabaseTargets(
            mongo_port=self.setup.services.archive.port,
            neo4j_port=self.setup.services.graph.port,
            archive_database=self.archive.database,
            archive_entry=self.archive.keyring_entry,
            archive_field=self.archive.keyring_field,
            graph_entry=self.memory.keyring_entry,
            graph_user_field=self.memory.user_field,
            graph_password_field=self.memory.password_field,
        )
        probe = NativeProbe(self.runner, profile.dpkg_query)
        policy = database_policy(profile.database_policy_file)
        self.packages = AptHistory(
            profile.apt_history,
            profile.database_state,
            {
                "prerequisites": profile.prerequisite_packages,
                "mongodb": policy.mongodb.packages,
                "neo4j": policy.neo4j.packages,
            },
            profile.apt_history_max_bytes,
        )
        self.databases = DatabaseInstaller(
            policy,
            targets,
            self.runner,
            probe,
            self.runtime.secrets,
            profile.database_state,
            packages=self.packages,
        )
        self.capture = capture_deployment(profile.capture_deployment_file)
        self.capture_policy = capture_queue_policy(profile.capture_policy_file)
        self.worker_policy = worker_unit_policy(profile.worker_policy_file)
        self.continuity = continuity_config(profile.continuity_file)
        self.snapshot_worker = worker_config(profile.snapshot_worker_file)
        self.recall = recall_deployment(profile.recall_deployment_file, migrate=migrate)
        try:
            self.refresh = RefreshDeployment.model_validate_json(
                profile.refresh_deployment_file.read_bytes()
            )
        except (OSError, ValidationError) as exc:
            raise SetupError(
                "installation briefing refresh deployment cannot be read or validated"
            ) from exc
        self.finishing = finishing_config(profile.finish_file)
        self.hook_policy = claude_hook_policy(profile.hook_policy_file)
        self.hooks = ClaudeHookInstaller(
            profile.claude_settings, profile.state_root / "hooks", self.hook_policy
        )
        self.timer = FinishingInstaller(
            profile.runtime.manager.units_directory,
            # The folder keeps its 0.2.0 name: it holds the lock older installers also take.
            profile.state_root / "nightly-units",
            profile.runtime.manager.systemctl,
            finishing_timer_policy(profile.finish_policy_file),
        )
        self.capture_install = capture_installation(
            profile.runtime.runtime.executable,
            profile.capture_deployment_file,
            profile.capture_policy_file,
            self.capture,
            self.capture_policy,
        )
        manager = profile.runtime.manager.model_copy(
            update={"state_directory": profile.state_root / "application-units"}
        )
        self.application_units = UserServiceInstaller(manager, self.worker_policy)
        self._validate()
        self._inputs = self._fingerprints()

    def _validate(self) -> None:
        self._validate_hooks()
        if self.refresh.continuity_config != self.profile.continuity_file:
            raise SetupError("briefing refresh uses a different continuity deployment")
        self._validate_finishing()
        self._validate_ports()
        self._validate_registry()

    def _validate_hooks(self) -> None:
        p, runtime = self.profile, self.profile.runtime.runtime
        if any(
            value != p.instance
            for value in (
                self.capture.instance,
                self.continuity.instance,
                self.recall.instance,
                self.refresh.instance,
                self.finishing.instance,
            )
        ):
            raise SetupError("installation deployment owners differ")
        if self.capture.config != runtime.setup_file or self.recall.config != runtime.setup_file:
            raise SetupError("native hooks must use the installed setup profile")
        if (
            self.capture.archive_config != runtime.archive_file
            or self.capture.memory_config != p.memory_file
            or self.capture.search_config != runtime.search_file
            or self.recall.archive_config != runtime.archive_file
            or self.recall.service_config != p.memory_service_file
        ):
            raise SetupError(
                "native hooks must use the installed archive, graph and service profiles"
            )
        if self.capture.cwd != runtime.cwd or self.recall.cwd != runtime.cwd:
            raise SetupError("hook and runtime working directories differ")
        if self.capture.extraction_config not in (None, p.runtime.extraction_file) or (
            self.capture.service_config not in (None, p.memory_service_file)
        ):
            raise SetupError("the capture must use the installed execution and memory service")

    def _validate_finishing(self) -> None:
        p, runtime = self.profile, self.profile.runtime.runtime
        if self.finishing.executable != runtime.executable or any(
            path not in (None, p.runtime.notes_identity_file)
            for path in (
                self.finishing.model_file,
                self.finishing.card_model_file,
                self.finishing.lesson_model_file,
            )
        ):
            raise SetupError(
                "finishing-chain command or notes identity differs from the installed runtime"
            )
        briefings = self.finishing.briefings
        if briefings is not None and briefings.service_config not in (None, p.memory_service_file):
            raise SetupError("the briefing stage must compose on the installed memory service")
        if tuple(self.finishing.common) != self._common():
            raise SetupError("finishing-chain stages must use the installed store configuration")
        if (
            self.finishing.extraction_config != p.runtime.extraction_file
            or self.finishing.search_config != runtime.search_file
        ):
            raise SetupError(
                "finishing-chain stages must use the installed execution and search policies"
            )

    def _validate_ports(self) -> None:
        if (
            len(
                {
                    self.service.bind.port,
                    *(
                        endpoint.port
                        for endpoint in (
                            self.setup.services.archive,
                            self.setup.services.graph,
                            self.setup.services.encoder,
                            self.setup.services.reranker,
                            self.setup.services.notes,
                        )
                    ),
                }
            )
            != 6
        ):
            raise SetupError("memory service and runtime ports must be distinct")

    def _validate_registry(self) -> None:
        registries = [self.continuity.registry, self.snapshot_worker.registry]
        if self.finishing.briefings is not None:
            judge = judge_deployment(
                self.finishing.briefings.judge_config,
                self.profile.max_profile_bytes,
                "installed finishing-chain judge configuration is invalid",
            )
            registries.append(judge.registry)
        selected = next((registry for registry in registries if registry is not None), None)
        if selected is None:
            return
        if any(registry != selected for registry in registries):
            raise SetupError("continuity, snapshot and finishing-chain judge registries must agree")
        if selected.records_dir != self.profile.state_root / "worker-records":
            raise SetupError("worker registry records must use the installation state directory")
        if selected.folder_roots != (self.snapshot_worker.input_root,):
            raise SetupError("worker registry cleanup roots must match snapshot input root only")

    def _fingerprints(self) -> dict[str, str]:
        p, r = self.profile, self.profile.runtime.runtime
        paths = {
            self.profile_path,
            r.setup_file,
            r.archive_file,
            r.search_file,
            r.service_file,
            r.onnx_file,
            p.memory_file,
            p.memory_service_file,
            p.continuity_file,
            p.snapshot_worker_file,
            p.capture_deployment_file,
            p.capture_policy_file,
            p.recall_deployment_file,
            p.refresh_deployment_file,
            p.finish_file,
            p.runtime.extraction_file,
        }
        paths.update(
            path
            for path in (
                p.database_policy_file,
                p.worker_policy_file,
                p.finish_policy_file,
                p.hook_policy_file,
            )
            if path is not None
        )
        if self.finishing.briefings is not None:
            paths.add(self.finishing.briefings.judge_config)
        policy = batch_policy()
        return {str(path): input_digest(path, policy) for path in sorted(paths)}

    def _common(self) -> tuple[str, ...]:
        return (
            "--config",
            str(self.profile.runtime.runtime.setup_file),
            "--archive-config",
            str(self.profile.runtime.runtime.archive_file),
            "--memory-config",
            str(self.profile.memory_file),
        )

    def _units(self) -> dict[str, WorkerUnit]:
        p, r = self.profile, self.profile.runtime.runtime
        service = WorkerUnit(
            description="Anamnema memory service",
            cwd=r.cwd,
            scope="user",
            command=(
                str(r.executable),
                "serve",
                *self._common(),
                "--search-config",
                str(r.search_file),
                "--service-config",
                str(p.memory_service_file),
                "--extraction-config",
                str(p.runtime.extraction_file),
                "--lesson-model-file",
                str(p.runtime.notes_identity_file),
                "--card-model-file",
                str(p.runtime.notes_identity_file),
                # The repeat merge of stored windows and web facts runs on the service.
                "--merge-model-file",
                str(p.runtime.notes_identity_file),
            ),
        )
        return {
            "anamnema-memory.service": service,
            "anamnema-capture.service": self.capture_install.watcher,
        }

    def _bindings(self) -> tuple[HookBinding, ...]:
        p, r = self.profile, self.profile.runtime.runtime
        continuity = continuity_bindings(
            ContinuityHooks(
                executable=r.executable,
                continuity_config=p.continuity_file,
                worker_config=p.snapshot_worker_file,
                producer_timeout_seconds=producer_policy().timeout_seconds,
            ),
            self.hook_policy,
        )
        refresh = HookBinding(
            event="UserPromptSubmit",
            command=(
                str(r.executable),
                "briefing-refresh",
                "--deployment",
                str(p.refresh_deployment_file),
            ),
            timeout_seconds=recall_policy().hook_timeout_seconds,
        )
        return (
            *continuity,
            *self.capture_install.hooks,
            recall_binding(r.executable, p.recall_deployment_file, recall_policy()),
            refresh,
            action_binding(r.executable, p.recall_deployment_file, action_hook_policy()),
            *result_bindings(r.executable, p.recall_deployment_file, result_hook_policy()),
            web_capture_binding(
                r.executable, p.state_root, web_capture_policy(), self._web_chain()
            ),
            *(
                (web_kick_binding(r.executable, p.state_root, web_capture_policy(), chain),)
                if (chain := self._web_chain())
                else ()
            ),
            window_binding(r.executable, p.recall_deployment_file, window_hook_policy()),
            review_binding(
                r.executable,
                p.recall_deployment_file,
                p.refresh_deployment_file,
                turn_review_policy(),
            ),
            display_binding(r.executable, p.state_root / "display", turn_review_policy()),
        )

    def _reads(self) -> tuple[str, ...]:
        """The folders whose files the hooks tell Claude to read: the continuity reads and
        snapshots, and the briefings."""
        folders = (self.continuity.state_root, self.refresh.briefing_root)
        return tuple(read_rule(folder) for folder in dict.fromkeys(folders))

    def _web_chain(self) -> tuple[str, ...]:
        """The arguments a web save passes to the detached extraction and store run.

        The judge is the finishing pass's own judge; with none configured the capture says each
        search waits for ``web-extract``. The store uses the installed notes model as its merge
        model, as the batch store does.
        """
        briefings = self.finishing.briefings
        if briefings is None:
            return ()
        p, r = self.profile, self.profile.runtime.runtime
        facts = p.state_root / web_extract_policy()[0].facts_folder
        # web-store goes through the memory service, which runs the repeat merge on its own
        # model; the chain names only the files and the service it reaches.
        store = (*self._common(), "--service-config", str(p.memory_service_file))
        return (
            "--facts-dir",
            str(facts),
            "--judge-config",
            str(briefings.judge_config),
            "--instance",
            p.instance,
            "--chain-executable",
            str(r.executable),
            *(f"--store-arg={value}" for value in store),
        )

    def _timer_units(self) -> dict[str, str]:
        p, r = self.profile, self.profile.runtime.runtime
        return render_finishing(
            r.executable, p.finish_file, self._common(), r.cwd, self.timer.policy
        )

    def plan(self) -> dict[str, object]:
        return {
            "mode": "dry-run",
            "complete": False,
            "profile": "logged-in-user",
            "parent_death_cleanup_configured": self.snapshot_worker.registry is not None,
            "prerequisite_packages": list(self.profile.prerequisite_packages),
            "databases": self.databases.plan(),
            "runtimes": self.runtime.plan(),
            "application_units": sorted(self.application_units.plan(self._units())),
            "hooks": self.hooks.plan(self._bindings(), self._reads()),
            "finish": self.timer.plan(self._timer_units()),
            "requires": [
                "Debian 13",
                "logged-in user with unlocked Secret Service",
                "operator-provided Claude login",
                "explicit model download consent",
            ],
        }

    def apply(self, *, allow_downloads: bool, through: str = "verify") -> dict[str, Any]:
        operations: dict[str, Callable[[], Metrics]] = {
            "platform": self._platform,
            "prerequisites": self._prerequisites,
            "databases": self._databases,
            "models": partial(self._models, allow_downloads),
            "schema": self._schema,
            "services": self._services,
            "hooks": self._hooks,
            "schedule": self._schedule,
            "verify": self._verify,
        }
        if through not in operations:
            raise SetupError("unknown installation checkpoint")
        names = tuple(operations)
        names = names[: names.index(through) + 1]
        plan = BatchPlan(
            instance=self.profile.instance,
            session="native-installation",
            input_path=self.profile_path,
            input_digest=self._inputs[str(self.profile_path)],
            profile_digest=digest(dict(self._inputs.items())),
            stages=names,
        )
        journal = BatchJournal(self.profile.state_root / "jobs", plan, batch_policy())
        already_complete = journal.inspect().complete
        bound = {name: partial(self._call, operations[name]) for name in names}
        state = BatchRunner(journal, bound).run()
        if through == "verify" and already_complete:
            # A completed journal is history; a repeated apply still verifies live services.
            self._verify()
        return {
            "mode": "apply",
            "complete": state.complete and through == "verify",
            "job": plan.identity,
            "completed": [stage.name for stage in state.stages if stage.complete],
            "stopped_after": through,
            "data_removed": False,
            "parent_death_cleanup_configured": self.snapshot_worker.registry is not None,
        }

    def _call(self, action: Callable[[], Metrics]) -> Metrics:
        if self._fingerprints() != self._inputs:
            raise SetupError(
                "installation configuration changed; resume refused before the next effect"
            )
        return action()

    def _platform(self) -> Metrics:
        import pwd

        release = platform.freedesktop_os_release() if platform.system() == "Linux" else {}
        if release.get("ID") != "debian" or release.get("VERSION_ID") != "13" or os.getuid() == 0:
            raise SetupError("native installation requires a non-root Debian 13 login")
        user = pwd.getpwuid(os.getuid()).pw_name
        choices = self.setup.choices
        if choices.run_when_logged_out is True or choices.service_scope == "system":
            raise SetupError(
                "first profile does not support unattended or system-scope application workers"
            )
        if any(
            account not in (None, user)
            for account in (
                choices.accounts.application,
                choices.accounts.models,
                choices.keyring_owner,
            )
        ):
            raise SetupError("application, model and keyring accounts must be the logged-in user")
        units = self.profile.runtime.manager.units_directory
        home_folders.record(self.profile.state_root, (units, home_folders.timer_folder()))
        return {"supported": True}

    def _databases(self) -> Metrics:
        for name in ("mongodb", "neo4j"):
            self.databases.apply(name)
        return {"verified": 2, "packages_added": len(self.packages.added())}

    def _prerequisites(self) -> Metrics:
        prefix = list(self.databases.policy.privileged)
        commands = (
            [*prefix, "apt-get", "update"],
            [
                *prefix,
                "env",
                "DEBIAN_FRONTEND=noninteractive",
                "apt-get",
                "install",
                "--assume-yes",
                "--no-install-recommends",
                "--",
                *self.profile.prerequisite_packages,
            ],
        )
        for command in commands:
            if "install" in command:
                # The marker goes into this exact command, so apt's history ties its packages
                # to this installation (package_ledger).
                at = command.index("--")
                command = [*command[:at], *self.packages.intend("prerequisites"), *command[at:]]
            result = self.runner(command, None, self.databases.policy.command_seconds, None)
            if result.code:
                raise SetupError(
                    "native prerequisite preparation failed; check sudo authorization and APT state"
                )
        return {"packages_requested": len(self.profile.prerequisite_packages)}

    def _schema(self) -> Metrics:
        graph = connect_graph(self.setup, self.archive, self.memory)
        try:
            graph.ensure_schema()
        finally:
            graph.close()
        return {"ready": True}

    def _models(self, allow_downloads: bool) -> Metrics:
        return dict(self.runtime.apply(allow_downloads=allow_downloads).items())

    def _services(self) -> Metrics:
        self.application_units.apply(self._units())
        wait_ready(
            self._health,
            self.profile.runtime.readiness_seconds,
            self.profile.runtime.poll_seconds,
            "memory service",
        )
        return {"active": 2}

    def _hooks(self) -> Metrics:
        worker_config(self.profile.snapshot_worker_file)
        self.application_units.apply(self._units())
        self.hooks.apply(self._bindings(), self._reads())
        # The one fact a typed command needs to fill in everything else (installed.py).
        settings_files.save(
            "installation.json",
            {
                "profile": str(self.profile_path),
                "recall_deployment": str(self.profile.recall_deployment_file),
            },
        )
        return {"registered": len(self._bindings()), "read_rules": len(self._reads())}

    def _schedule(self) -> Metrics:
        self.timer.apply(self._timer_units())
        return {"timers": 1}

    def check_health(self) -> None:
        """Read-only: the memory service answers its health path with this install's token."""
        self._health()

    def application_units_wanted(self) -> list[str]:
        """The names of the background services this installation runs."""
        return sorted(self._units())

    def hooks_changed(self) -> bool:
        """Read-only: whether the assistant's hooks differ from what this installation wants."""
        return bool(self.hooks.plan(self._bindings(), self._reads())["changed"])

    def _health(self) -> None:
        access = [item for item in self.service.access if item.instance == self.profile.instance]
        if len(access) != 1:
            raise SetupError("memory service needs this installation's explicit bearer selector")
        token = self.runtime.secrets.lookup(access[0].entry, access[0].field)
        if not token or any(not 33 <= ord(character) <= 126 for character in token):
            raise SetupError("memory service credential is not a valid bearer token")
        connection = http.client.HTTPConnection(
            self.service.bind.host,
            self.service.bind.port,
            timeout=self.service.body_timeout_seconds,
        )
        try:
            connection.request(
                "GET", self.service.health_path, headers={"Authorization": "Bearer " + token}
            )
            with connection.getresponse() as response:
                if response.status != 200:
                    if response.status == 503:
                        raise ServiceNotReady("memory service is not ready (HTTP 503)")
                    raise SetupError("installed memory service did not pass authenticated health")
                if (
                    len(response.read(self.service.max_response_bytes + 1))
                    > self.service.max_response_bytes
                ):
                    raise SetupError("installed memory health response exceeded its bound")
        except (ConnectionError, TimeoutError) as exc:
            raise ServiceNotReady(
                f"installed memory service transport not ready ({type(exc).__name__})"
            ) from exc
        except (OSError, http.client.HTTPException) as exc:
            raise SetupError("installed memory service is not ready; owned units retained") from exc
        finally:
            connection.close()

    def _verify(self) -> Metrics:
        self._databases()
        self.runtime.verify()
        self.application_units.apply(self._units())
        self._health()
        self.hooks.plan(self._bindings(), self._reads())
        result = self.runner(
            [str(self.timer.systemctl), "--user", "is-active", "--quiet", self.timer.timer],
            None,
            self.timer.policy.command_seconds,
            None,
        )
        if result.code:
            raise SetupError("installed finishing-chain timer is not active")
        return {"verified": True}


def prepared(path: Path, *, apply: bool) -> tuple[NativeInstaller, dict[str, list[str]]]:
    """The installer for the profile at ``path``, and the 0.2.0 names each file still holds.

    Every file is read with its old names renamed in memory and every conflict refused first:
    the profile, its recall deployment and the timer receipt. Only then, with ``apply``, are the
    profile and the recall deployment rewritten; the receipt is renamed under the installer's
    lock when its units are next changed. A dry run writes nothing.
    """
    installer = NativeInstaller(install_profile(path, migrate=True), path, migrate=True)
    limit = installer.profile.max_profile_bytes
    recall = installer.profile.recall_deployment_file
    renames = {
        str(path): list(pending(path, PROFILE_NAMES, limit)),
        str(recall): list(pending(recall, RECALL_NAMES, limit)),
    }
    if installer.timer.legacy_pending():
        renames[str(installer.timer.legacy)] = [installer.timer.receipt.name]
    renames = {name: keys for name, keys in renames.items() if keys}
    if not apply or not renames:
        return installer, renames
    rewrite(path, PROFILE_NAMES, limit)
    rewrite(recall, RECALL_NAMES, limit)
    return NativeInstaller(install_profile(path), path), renames
