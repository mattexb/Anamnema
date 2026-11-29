"""An assistant's pictures: the file in its folder and its record in the store.

Ported from the source project (7b8d1c9, alignment feature 10, 2026-11-28): ``images.py`` and
``settings_images.py``. A picture is kept once, under
its content hash, in the folder of its place (an instance, or ``shared_place``) and kind:
``<root>/<place>/<kind>/<sha256>.<ext>``. Its record carries who holds it, its status and, once
replaced, the picture that replaced it. Each time an assistant meets a picture a sighting is
written apart from the file, so history never depends on the bytes still being there.

- Identity pictures (``protected_kinds``) are never replaced or discarded.
- A replaced or discarded picture keeps its record, marked, so old notes still lead somewhere;
  its file is removed only when no assistant holds it any more.
- An assistant reads only pictures it holds; matching bytes alone never make a picture shared.
- Nothing is read from a substrate's own image folders: a picture enters only when added.

On one machine ``root`` is a local folder the operator names (``config/images.json``); it has
no default, so pictures are off until it is set. the source project's share mount and its remote picture
route exist for machines away from home and are not needed here.
"""

import hashlib
import os
from pathlib import Path
from typing import Any

from neo4j import ManagedTransaction

from anamnema.archive_models import digest
from anamnema.card_graph import CardGraph
from anamnema.graph_store import GraphStore, MemoryDenied, query
from anamnema.image_policy import ImagePolicy, Picture, folder, recognise
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import SetupError
from anamnema.speech import scrub
from anamnema.speech_policy import SpeechPolicy, speech_policy

CURRENT, REPLACED, DISCARDED = "current", "replaced", "discarded"
# How a picture relates to an entity: what it was taken for, or who or what it caught.
ENTITY_ROLES = ("taken_for", "appears_in")
RECORD = (
    ".*, added_at: toString(i.added_at), closed_at: toString(i.closed_at), passage_vector: null"
)


class ImageFiles:
    """The pictures under the configured root."""

    def __init__(self, policy: ImagePolicy) -> None:
        self.policy = policy

    def relative(self, place: str, kind: str, picture: Picture) -> str:
        """Where a picture goes, relative to the root."""
        return f"{folder(place, 'place')}/{folder(kind, 'kind')}/{picture.sha256}.{picture.ext}"

    def write(self, relative: str, picture: Picture) -> None:
        """Write the picture once, then read it back and compare its hash."""
        root = self.policy.kept_root()
        if not root.is_dir():
            raise SetupError(f"images: no folder at {root}")
        path = root / relative
        if path.is_file() and self._hash(path) == picture.sha256:
            return
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        part = path.with_name(f".{path.name}.part")
        try:
            part.write_bytes(picture.data)
            os.replace(part, path)
        except OSError as exc:
            raise SetupError(f"images: writing {relative}: {exc}") from exc
        if self._hash(path) != picture.sha256:
            raise SetupError(f"images: {relative} does not match after writing")

    def read(self, relative: str) -> bytes:
        try:
            return (self.policy.kept_root() / relative).read_bytes()
        except OSError as exc:
            raise SetupError(f"images: reading {relative}: {exc}") from exc

    def remove(self, relative: str) -> bool:
        """Remove a picture no assistant holds any more; False when it was already gone."""
        try:
            (self.policy.kept_root() / relative).unlink()
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise SetupError(f"images: removing {relative}: {exc}") from exc
        return True

    def where(self, image: dict[str, Any]) -> str:
        """The picture's file when it is readable here, else the command that writes it here."""
        if self.policy.root is not None and image.get("path"):
            path = self.policy.root / str(image["path"])
            if path.is_file():
                return str(path)
        return f"anamnema image show --instance <you> --id {image.get('id')} --out <file>"

    @staticmethod
    def _hash(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()


class ImageRecords:
    """Picture records and sightings in the store, each held to the asking assistant."""

    def __init__(
        self,
        store: GraphStore,
        policy: ImagePolicy,
        encoder: CPUEncoder | None = None,
        speech: SpeechPolicy | None = None,
    ) -> None:
        self.store, self.policy, self.encoder = store, policy, encoder
        self.speech = speech or speech_policy()
        self.files = ImageFiles(policy)
        self.image, self.sighting = policy.image_label, policy.sighting_label
        self.note = store.settings.note_label

    def _write(self, statement: str, **params: Any) -> list[dict[str, Any]]:
        def work(tx: ManagedTransaction) -> list[dict[str, Any]]:
            return query(tx, statement, **params)

        return self.store.write(work)

    def ensure_schema(self) -> None:
        """The unique ids of records and sightings."""
        for label in (self.image, self.sighting):
            self._write(
                f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS "
                f"FOR (x:{label}) REQUIRE x.id IS UNIQUE"
            )

    def _clean(self, description: str) -> str:
        """A description is hand-written text delivered in recall lines, so one holding a
        secret is refused as ``remember`` refuses it (the source project has no check)."""
        if description and scrub(description, self.speech)[1]:
            raise SetupError("a picture description holding a secret is not stored")
        return description

    def _vector(self, text: str, passage: bool) -> list[float]:
        if self.encoder is None:
            raise SetupError("images: finding by meaning needs the encoder")
        return list(self.encoder.encode([text], passage=passage)[0])

    def add(
        self,
        instance: str,
        data: bytes,
        kind: str,
        description: str,
        origin: str,
        session: str | None = None,
        shared_with: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Keep a picture in the assistant's own place and record that it saw it; with
        ``shared_with`` it goes to the shared place, held by it and every instance named (a
        decision, never inferred from matching bytes). The same bytes added again by the same
        assistant are the same picture: only a sighting is added."""
        picture = recognise(data, self.policy)
        description = self._clean(description)
        others = [folder(other, "instance") for other in shared_with if other != instance]
        place = self.policy.shared_place if others else folder(instance, "instance")
        relative = self.files.relative(place, kind, picture)
        image_id = f"{place}:{picture.sha256}"
        self.files.write(relative, picture)
        image = self._write(
            f"MERGE (i:{self.image} {{id: $id}}) "
            "ON CREATE SET i.sha256=$sha256, i.ext=$ext, i.bytes=$bytes, i.place=$place, "
            "i.kind=$kind, i.path=$path, i.holders=[$instance], i.status=$current, "
            "i.description=$description, i.added_by=$instance, i.added_at=datetime() "
            "SET i.holders = i.holders + [h IN [$instance] + $others WHERE NOT h IN i.holders] "
            f"CREATE (s:{self.sighting} {{id: randomUUID(), instance: $instance, "
            "origin: $origin, session: $session, at: datetime()})-[:OF]->(i) "
            f"RETURN i {{{RECORD}}} AS image",
            id=image_id,
            sha256=picture.sha256,
            ext=picture.ext,
            bytes=len(data),
            place=place,
            kind=folder(kind, "kind"),
            path=relative,
            instance=instance,
            current=CURRENT,
            description=description,
            origin=origin,
            session=session,
            others=others,
        )[0]["image"]
        if self.encoder is not None and image.get("description"):
            # The first description is the one kept, so its vector is set once.
            self._write(
                f"MATCH (i:{self.image} {{id: $id}}) WHERE i.passage_vector IS NULL "
                "SET i.passage_vector = $vector",
                id=image_id,
                vector=self._vector(str(image["description"]), True),
            )
        return dict(image)

    def find(self, instance: str, text: str) -> list[dict[str, Any]]:
        """The assistant's current pictures closest in meaning to ``text``, best first, each
        with its cosine score; at most ``find_limit``."""
        rows = self.store.read(
            f"MATCH (i:{self.image}) "
            "WHERE $instance IN i.holders AND i.status = $current AND i.passage_vector IS NOT NULL "
            "WITH i, vector.similarity.cosine(i.passage_vector, $vector) AS score "
            f"ORDER BY score DESC LIMIT $limit RETURN i {{{RECORD}}} AS image, score",
            instance=instance,
            current=CURRENT,
            vector=self._vector(text, False),
            limit=self.policy.find_limit,
        )
        # Neo4j scores cosine as (1 + cosine) / 2; the answer gives the cosine itself.
        return [{**row["image"], "score": round(2 * float(row["score"]) - 1, 4)} for row in rows]

    def get(self, instance: str, image_id: str) -> tuple[dict[str, Any], bytes | None]:
        """The record and, while the picture is current, its bytes."""
        image = self._owned(instance, image_id)
        if image["status"] != CURRENT:
            return image, None
        return image, self.files.read(str(image["path"]))

    def images(self, instance: str, kind: str | None = None) -> list[dict[str, Any]]:
        """The assistant's current pictures, newest first."""
        rows = self.store.read(
            f"MATCH (i:{self.image}) "
            "WHERE $instance IN i.holders AND i.status = $current "
            "AND ($kind IS NULL OR i.kind = $kind) "
            f"RETURN i {{{RECORD}}} AS image ORDER BY i.added_at DESC",
            instance=instance,
            current=CURRENT,
            kind=kind,
        )
        return [dict(row["image"]) for row in rows]

    def link_note(self, instance: str, image_id: str, note: str) -> None:
        """Tie one of the assistant's notes to a picture it holds, so the note brings it back."""
        self._owned(instance, image_id, current_only=True)
        rows = self._write(
            f"MATCH (i:{self.image} {{id: $image}}), "
            f"(n:{self.note} {{id: $note, instance: $instance}}) "
            "MERGE (n)-[r:SHOWS]->(i) ON CREATE SET r.at = datetime() "
            "RETURN count(r) AS linked",
            image=image_id,
            note=digest([instance, note]),
            instance=instance,
        )
        if not rows or not rows[0]["linked"]:
            raise MemoryDenied(f"note {note} is not {instance}'s")

    def unlink_note(self, instance: str, image_id: str, note: str) -> bool:
        """Take a wrong note link off a picture; whether there was one."""
        self._owned(instance, image_id)
        rows = self._write(
            f"MATCH (n:{self.note} {{id: $note, instance: $instance}})-[r:SHOWS]->"
            f"(i:{self.image} {{id: $image}}) DELETE r RETURN count(r) AS removed",
            image=image_id,
            note=digest([instance, note]),
            instance=instance,
        )
        return bool(rows and rows[0]["removed"])

    def describe(self, instance: str, image_id: str, description: str) -> dict[str, Any]:
        """Correct what a picture's record says it shows, and its search vector with it."""
        self._owned(instance, image_id)
        description = self._clean(description)
        if self.encoder is not None:
            self._write(
                f"MATCH (i:{self.image} {{id: $id}}) "
                "SET i.description = $text, i.passage_vector = $vector",
                id=image_id,
                text=description,
                vector=self._vector(description, True),
            )
        else:
            self._write(
                f"MATCH (i:{self.image} {{id: $id}}) SET i.description = $text",
                id=image_id,
                text=description,
            )
        return {"id": image_id, "description": description}

    def link_entity(self, instance: str, image_id: str, entity: str, role: str) -> None:
        """Tie a picture to one of the assistant's entities: ``taken_for`` is what it was taken
        to show, ``appears_in`` what it caught without meaning to; one picture can hold both."""
        if role not in ENTITY_ROLES:
            raise SetupError(f"image: role is one of {', '.join(ENTITY_ROLES)}, not {role!r}")
        self._owned(instance, image_id, current_only=True)
        rows = self._write(
            f"MATCH (i:{self.image} {{id: $image}}), "
            f"(e:{self.store.settings.entity_label} {{id: $key, instance: $instance}}) "
            "WHERE e.status <> 'dropped' "
            "MERGE (i)-[r:DEPICTS {role: $role}]->(e) ON CREATE SET r.at = datetime() "
            "RETURN count(r) AS linked",
            image=image_id,
            key=CardGraph.key(instance, entity),
            instance=instance,
            role=role,
        )
        if not rows or not rows[0]["linked"]:
            raise MemoryDenied(f"entity {entity} is not {instance}'s")

    def replace(
        self, instance: str, image_id: str, data: bytes, description: str, origin: str
    ) -> dict[str, Any]:
        """A new picture takes the old one's place: the old record is marked replaced and points
        to it, and the old file goes once no assistant holds it."""
        old = self._owned(instance, image_id, current_only=True)
        self._protect(old)
        self._clean(description)
        new = self.add(instance, data, str(old["kind"]), description, origin)
        if new["id"] == old["id"]:
            raise SetupError("image: the replacement is the same picture")
        self._let_go(instance, old, REPLACED, {"replaced_by": new["id"]})
        return new

    def for_notes(self, instance: str, notes: list[str]) -> dict[str, list[dict[str, Any]]]:
        """The current pictures each of these notes is linked to and the assistant holds."""
        if not notes:
            return {}
        rows = self.store.read(
            f"MATCH (n:{self.note} {{instance: $instance}})-[:SHOWS]->(i:{self.image}) "
            "WHERE n.note_id IN $notes AND $instance IN i.holders AND i.status = $current "
            "RETURN n.note_id AS note, i {.id, .kind, .description, .path} AS image "
            "ORDER BY note, i.added_at",
            instance=instance,
            notes=notes,
            current=CURRENT,
        )
        found: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            found.setdefault(str(row["note"]), []).append(dict(row["image"]))
        return found

    def rekind(self, instance: str, image_id: str, kind: str, reason: str) -> dict[str, Any]:
        """Move a current picture to another kind (its folder), keeping its id, holders and
        sightings: the file is written under the new kind and checked before the old one goes."""
        image = self._owned(instance, image_id, current_only=True)
        if kind == image["kind"]:
            raise SetupError(f"image {image_id} is already {kind}")
        picture = recognise(self.files.read(str(image["path"])), self.policy)
        relative = self.files.relative(str(image["place"]), kind, picture)
        self.files.write(relative, picture)
        moved = self._write(
            f"MATCH (i:{self.image} {{id: $id}}) "
            "SET i.kinds_before = coalesce(i.kinds_before, []) + [i.kind + ': ' + $reason], "
            f"i.kind = $kind, i.path = $path RETURN i {{{RECORD}}} AS image",
            id=image_id,
            kind=kind,
            path=relative,
            reason=reason,
        )
        self.files.remove(str(image["path"]))
        return dict(moved[0]["image"])

    def discard(self, instance: str, image_id: str, reason: str) -> dict[str, Any]:
        """The assistant no longer keeps a working picture; its record stays, marked discarded
        once no assistant holds it."""
        image = self._owned(instance, image_id, current_only=True)
        self._protect(image)
        return self._let_go(instance, image, DISCARDED, {"discard_reason": reason})

    def _let_go(
        self, instance: str, image: dict[str, Any], status: str, extra: dict[str, Any]
    ) -> dict[str, Any]:
        result = self._write(
            f"MATCH (i:{self.image} {{id: $id}}) "
            "SET i.holders = [h IN i.holders WHERE h <> $instance] "
            "SET i += CASE WHEN size(i.holders) = 0 THEN $extra ELSE {} END "
            "SET i.status = CASE WHEN size(i.holders) = 0 THEN $status ELSE i.status END, "
            "i.closed_at = CASE WHEN size(i.holders) = 0 THEN datetime() ELSE i.closed_at END "
            f"RETURN i {{{RECORD}}} AS image",
            id=image["id"],
            instance=instance,
            status=status,
            extra=extra,
        )[0]["image"]
        if not result["holders"]:
            self.files.remove(str(image["path"]))
        return dict(result)

    def _protect(self, image: dict[str, Any]) -> None:
        if image["kind"] in self.policy.protected_kinds:
            raise SetupError(f"image: {image['kind']} pictures are never replaced or discarded")

    def _owned(self, instance: str, image_id: str, current_only: bool = False) -> dict[str, Any]:
        rows = self.store.read(
            f"MATCH (i:{self.image} {{id: $id}}) "
            "WHERE $instance IN i.holders OR (i.status <> $current AND EXISTS { "
            f"MATCH (:{self.sighting} {{instance: $instance}})-[:OF]->(i) }}) "
            f"RETURN i {{{RECORD}}} AS image",
            id=image_id,
            instance=instance,
            current=CURRENT,
        )
        if not rows:
            raise MemoryDenied(f"image {image_id} is not {instance}'s")
        image = dict(rows[0]["image"])
        if current_only and image["status"] != CURRENT:
            raise SetupError(f"image {image_id} is {image['status']}")
        return image
