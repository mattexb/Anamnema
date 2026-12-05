"""``anamnema rebuild-session``: the detached job a compaction starts (``compaction_rebuild``).

Ported from the source project (7b8d1c9, alignment feature 12, 2026-11-28): ``run_rebuild`` of
``cli/briefings.py``, with its groups (``compaction_merge``). Under the finishing chain's lock it
reads the recorded members, plans each from its first subjects looked up again, rebuilds the
groups that moved through the chain's own briefing builds, and publishes only while the rebuild
is still the session's newest and every member is still held: a merged page for this session,
a member rebuilt alone for every session that holds it. It records what became of each.
"""

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from anamnema.archive_access import keyring_secret
from anamnema.archive_models import digest
from anamnema.briefing_change import rebuild_policy
from anamnema.briefing_files import BriefFiles, brief_file_policy
from anamnema.briefing_refresh import record_replacements, record_session_replacements
from anamnema.compaction_merge import (
    Member,
    Resolver,
    change_of,
    member_of,
    plan_of,
    rebuild_groups,
)
from anamnema.compaction_rebuild import (
    DONE,
    FAILED,
    FILES,
    RUNNING,
    read_record,
    record_path,
    records,
    session_bundles,
    update,
)
from anamnema.graph_store import GraphStore, connect_graph
from anamnema.ingest_config import ArchiveSettings, archive_settings
from anamnema.memory_config import load_memory
from anamnema.nightly import Nightly, NightlyConfig, nightly_config
from anamnema.search_services import CPUEncoder, LocalJSON, load_search_services
from anamnema.setup_config import SetupConfig, SetupError, load_config
from anamnema.subject_log import subject_policy
from anamnema.subjects import Resolved, resolve

ERROR_CHARACTERS = 300


def add_rebuild_session(parser: argparse.ArgumentParser) -> None:
    """``anamnema rebuild-session --nightly-config FILE --session ID --generation G``."""
    parser.add_argument(
        "--finish-config", "--nightly-config", dest="finish_config", type=Path, required=True
    )
    parser.add_argument("--session", required=True)
    parser.add_argument("--generation", required=True)
    for option in ("config", "archive-config", "memory-config"):
        parser.add_argument(f"--{option}", type=Path)


def resolver_for(
    setup: SetupConfig, archive: ArchiveSettings, config: NightlyConfig, store: GraphStore
) -> Resolver:
    """A subject looked up in the store now, through the installed encoder and subject policy."""
    policy = load_search_services(config.search_config)
    token = keyring_secret(setup, archive, policy.encoder_keyring_entry, policy.token_field)
    encoder = CPUEncoder(LocalJSON(setup.services.encoder, policy, token, policy.timeout_seconds))
    subjects = subject_policy()

    def found(subject: str) -> Resolved:
        vector = encoder.encode([subject], passage=False)[0]
        return resolve(store, vector, config.instance, subjects)

    return found


def run_rebuild_session(args: argparse.Namespace) -> dict[str, Any]:
    """Rebuild the recorded members by groups, recording what became of each."""
    config = nightly_config(args.finish_config)
    path = record_path(config.state_directory, config.instance, args.session, args.generation)
    record = update(path, pid=os.getpid())
    names = [str(m) for m in cast(list[object], record.get("members") or [])]
    try:
        setup, archive = load_config(args.config), archive_settings(args.archive_config)
        graph = connect_graph(setup, archive, load_memory(args.memory_config))
        try:
            outcome = _rebuild(config, graph, (setup, archive), args, names, path)
        finally:
            graph.close()
    except (SetupError, OSError) as exc:
        update(path, status=FAILED, error=str(exc)[:ERROR_CHARACTERS])
        raise
    failed = [str(s["stage"]) for s in outcome["stages"] if s.get("exit") != 0]
    status = DONE if read_record(path).get("status") == RUNNING else read_record(path)["status"]
    update(
        path,
        status=FAILED if failed and status == DONE else status,
        error=f"stages failed: {', '.join(failed)}" if failed else "",
        groups=outcome["groups"],
        merged=outcome["merged"],
        replaced=outcome["replaced"],
        published=outcome["published"],
        resolved=outcome["resolved"],
        unchanged=outcome["unchanged"],
        behind=outcome["behind"],
        finished=datetime.now(UTC).isoformat(),
    )
    stages = [{k: v for k, v in s.items() if k != "diagnostic"} for s in outcome["stages"]]
    return {"session": args.session, "generation": args.generation, "stages": stages}


def _rebuild(
    config: NightlyConfig,
    graph: GraphStore,
    profiles: tuple[SetupConfig, ArchiveSettings],
    args: argparse.Namespace,
    names: list[str],
    path: Path,
) -> dict[str, Any]:
    b = config.briefings
    if b is None:
        raise SetupError("the finishing chain has no briefing stage")
    nightly = Nightly(config, graph)
    files = BriefFiles(b.briefing_root, brief_file_policy())
    policy = rebuild_policy()
    with nightly.locked():
        members: dict[str, Member] = {n: member_of(files, config.instance, n) for n in names}
        try:
            resolver: Resolver | None = resolver_for(*profiles, config, graph)
            plans = {n: plan_of(m, resolver) for n, m in members.items()}
            resolved = True
        except SetupError:
            # The store cannot be searched by meaning now: each subject is rebuilt from its
            # first selectors alone, and the record says the lookup was skipped.
            plans = {n: plan_of(m, None) for n, m in members.items()}
            resolved = False
        changes = {n: change_of(graph, config.instance, members[n], plans[n]) for n in members}
        requests = records(config.state_directory) / f"{digest([config.instance, args.session])}"
        counter = iter(range(len(members) * 2 + 1))

        def build(subject: str, keys: list[str], parent: str, origins: list[dict[str, Any]]) -> Any:
            FILES.directory(requests)
            request = requests / f"{args.generation}.{next(counter)}.request.json"
            selectors = [k.split(":", 1) for k in keys]
            body = {
                "subject": subject,
                "selectors": [{"kind": kind, "value": value} for kind, value in selectors],
                "parent": parent,
                "origins": origins,
            }
            FILES.save(request, json.dumps(body).encode("utf-8"))
            try:
                return nightly.brief_stage("briefing", request)
            finally:
                request.unlink(missing_ok=True)

        outcome = rebuild_groups(members, plans, changes, build, policy)
        outcome["resolved"] = resolved
        outcome["published"] = _publish(config, args.session, path, names, outcome)
    return outcome


def _publish(
    config: NightlyConfig, session: str, path: Path, names: list[str], outcome: dict[str, Any]
) -> bool:
    """Publish only while this rebuild is the session's newest and every member is held."""
    b = config.briefings
    if b is None or read_record(path).get("status") != RUNNING:
        return False
    if not set(names) <= set(session_bundles(b.stack_root, config.instance, session)):
        return False
    limit = b.max_replacements_bytes
    record_session_replacements(
        config.state_directory, config.instance, session, outcome["merged"], limit
    )
    record_replacements(
        config.state_directory,
        config.instance,
        outcome["replaced"],
        b.max_replacements_bytes,
        outcome["behind"],
    )
    return True
