"""A compaction's rebuild by groups: each held briefing with the narrower ones under it.

Ported from the source project (7b8d1c9): ``groups_of``, ``origins``, ``covered`` and ``keeps_focus`` of
``rebuild.py`` and ``_rebuild_group`` of ``cli/briefings.py``. Each member is planned from the
subjects first asked behind it (its ``origins``, never the last rebuild's grown selectors), every
one looked up again in the store as it is now, so notes added since come in. A group in which
nothing moved past the threshold stands. A top briefing with narrower ones is rebuilt as one
page that keeps each subject as its own focus; when that page leaves a member without one of
its close notes, or is not ready, each member is rebuilt alone. A merged page replaces its
members for this session only; a member rebuilt alone replaces its old bundle as a timed
rebuild does.

Difference: the source project captures the window's marked lines first; here the queued PreCompact
capture stores them, so the rebuild reads what the capture worker has stored by then.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

from anamnema.briefing_change import Change, RebuildPolicy, changed_since
from anamnema.briefing_files import BriefFiles
from anamnema.briefing_select import brief_selector, select_briefing
from anamnema.graph_store import GraphStore
from anamnema.setup_config import SetupError
from anamnema.subjects import Resolved

Resolver = Callable[[str], Resolved]
# Builds one briefing from (subject, selector keys, parent, origins); returns the stage result.
Builder = Callable[[str, list[str], str, list[dict[str, Any]]], dict[str, Any]]


@dataclass(frozen=True)
class Member:
    """One held briefing as the rebuild reads it from its bundle."""

    identity: str
    subject: str
    parent: str
    origins: tuple[dict[str, Any], ...]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class Plan:
    """What a member is rebuilt from: its selector keys and the notes found close to it."""

    keys: list[str]
    close: list[str]


def member_of(files: BriefFiles, instance: str, identity: str) -> Member:
    """A held bundle's subject, parent and first asks; a bundle with none is its own first ask."""
    manifest, _ = files.read(instance, identity)
    metadata = dict(manifest.metadata)
    subject, keys = metadata.get("subject"), metadata.get("selectors")
    if not isinstance(subject, str) or not isinstance(keys, list):
        raise SetupError("held briefing has no subject or selectors to rebuild from")
    found = metadata.get("origins")
    origins = tuple(
        cast(dict[str, Any], o)
        for o in (found if isinstance(found, list) else [])
        if isinstance(o, dict)
        and isinstance(cast(dict[str, Any], o).get("subject"), str)
        and isinstance(cast(dict[str, Any], o).get("selectors"), list)
    ) or ({"subject": subject, "selectors": [str(k) for k in cast(list[object], keys)]},)
    parent = metadata.get("parent")
    return Member(identity, subject, parent if isinstance(parent, str) else "", origins, metadata)


def groups_of(members: dict[str, Member]) -> list[list[str]]:
    """Each top briefing with the held ones under it, top first; a briefing whose parent is not
    held is a top of its own."""

    def top(name: str) -> str:
        seen = {name}
        while (parent := members[name].parent) in members and parent not in seen:
            seen.add(parent)
            name = parent
        return name

    groups: dict[str, list[str]] = {}
    for name in sorted(members):
        groups.setdefault(top(name), []).append(name)
    return [
        [head, *sorted(n for n in names if n != head)] for head, names in sorted(groups.items())
    ]


def plan_of(member: Member, resolver: Resolver | None) -> Plan:
    """The member's first selectors with each first subject looked up again in the store now.

    Without a lookup (the encoder is down) the close notes are the ones the member's own first
    page cites, so a merge must still cite one of them: an empty list would pass every merge
    unchecked, where the source project fails the rebuild rather than merge blind."""
    keys: list[str] = []
    close: list[str] = []
    for origin in member.origins:
        keys += [str(k) for k in cast(list[object], origin["selectors"])]
        if resolver is not None:
            found = resolver(str(origin["subject"]))
            keys += [s.key for s in found.selectors]
            close += found.notes
    if resolver is None:
        cited = member.metadata.get("cited")
        close = [str(n) for n in cast(list[object], cited)] if isinstance(cited, list) else []
    return Plan(list(dict.fromkeys(keys)), list(dict.fromkeys(close)))


def change_of(store: GraphStore, instance: str, member: Member, plan: Plan) -> Change:
    """How far the member's subject moved since it was built, on the notes its plan holds now."""
    limit = store.settings.max_items
    selectors = tuple(brief_selector(key) for key in plan.keys[:limit])
    if not selectors:
        return changed_since({}, [])
    return changed_since(member.metadata, select_briefing(store, instance, selectors, limit).notes)


def keeps_focus(close: list[str], cited: list[str]) -> bool:
    """A member keeps its focus in a merge when the merged page cites one of its close notes,
    or when it has none to cite (the source project ``keeps_focus``)."""
    return not close or bool(set(close) & set(cited))


def _ready(result: dict[str, Any]) -> tuple[str, list[str]] | None:
    """The new bundle and the notes its first page cites, when the build is ready."""
    summary = result.get("summary")
    if result.get("exit") != 0 or not isinstance(summary, dict):
        return None
    summary = cast(dict[str, Any], summary)
    metadata = summary.get("metadata")
    cited = cast(dict[str, Any], metadata).get("cited") if isinstance(metadata, dict) else None
    if summary.get("status") != "ready" or not isinstance(summary.get("briefing"), str):
        return None
    return str(summary["briefing"]), [str(n) for n in cast(list[object], cited or [])]


def _note_unmoved(group: list[str], changes: dict[str, Change], outcome: dict[str, Any]) -> None:
    """Record each member of a group that did not move: behind with its reason, or unchanged."""
    for name in group:
        if changes[name].reason:
            outcome["behind"][name] = changes[name].reason
        else:
            outcome["unchanged"].append(name)


def _merge_group(
    group: list[str],
    members: dict[str, Member],
    plans: dict[str, Plan],
    build: Builder,
    policy: RebuildPolicy,
    outcome: dict[str, Any],
) -> bool:
    """Build one briefing for the whole group; True when it is ready and keeps every focus."""
    origins = [o for name in group for o in members[name].origins]
    asked = list(dict.fromkeys(str(o["subject"]) for o in origins))
    focus = "\n".join(f"{i}. {q}" for i, q in enumerate(asked, start=1))
    keys = list(dict.fromkeys(k for name in group for k in plans[name].keys))
    result = build(policy.question.format(focus=focus), keys, "", origins)
    outcome["stages"].append({**result, "stage": "briefing:" + "+".join(group)})
    ready = _ready(result)
    if ready and all(keeps_focus(plans[name].close, ready[1]) for name in group):
        outcome["merged"] |= {name: ready[0] for name in group}
        return True
    return False


def _rebuild_each(
    group: list[str],
    members: dict[str, Member],
    plans: dict[str, Plan],
    build: Builder,
    outcome: dict[str, Any],
) -> None:
    """Build every member of the group alone; a ready bundle under another name replaces it."""
    for name in group:
        member = members[name]
        result = build(member.subject, plans[name].keys, member.parent, list(member.origins))
        outcome["stages"].append({**result, "stage": f"briefing:{name}"})
        ready = _ready(result)
        if ready and ready[0] != name:
            outcome["replaced"][name] = ready[0]


def rebuild_groups(
    members: dict[str, Member],
    plans: dict[str, Plan],
    changes: dict[str, Change],
    build: Builder,
    policy: RebuildPolicy,
) -> dict[str, Any]:
    """Rebuild every group that moved; what replaces what, for the session and for everyone."""
    outcome: dict[str, Any] = {
        "stages": [],
        "merged": {},
        "replaced": {},
        "unchanged": [],
        "behind": {},
        "groups": [],
    }
    for group in groups_of(members):
        outcome["groups"].append(group)
        if not any(changes[name].due(policy) for name in group):
            _note_unmoved(group, changes, outcome)
            continue
        if len(group) > 1 and _merge_group(group, members, plans, build, policy, outcome):
            continue
        _rebuild_each(group, members, plans, build, outcome)
    return outcome
