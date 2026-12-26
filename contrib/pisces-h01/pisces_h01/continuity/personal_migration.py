"""Trusted local intake of references to a reviewed personal archive.

The signed Journal stores approval coordinates and a digest. The supplied archive
remains the evidence source. This module has no provider or action entry point.
"""
from dataclasses import dataclass, fields
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sys

from ..codec import Rejected, key, name, require, uid
from .journal import change, digest, integer
from .personal_state import FIELDS
from .threads import Threads

SCHEMA = "pisces.personal.archive/1"
RECEIPT = "pisces.personal.mount/1"
KINDS = {"self_report", "impression", "observed", "expected", "inference", "unknown", "withdrawn"}
MAX_BYTES = 2_000_000
MAX_RECORDS = 512


@dataclass(frozen=True)
class HistoricalClaim:
    source: str
    handle: str
    origin: str
    revision: int
    replaces: int | None
    topic: str
    field: str
    kind: str
    occurred: int
    available_at: int
    valid_until: int | None
    confidence: float
    value: str | None

    def __post_init__(self):
        for value in (self.source, self.handle, self.origin, self.topic):
            name(value, 120)
        require(self.field in FIELDS and self.kind in KINDS, "archive_claim")
        integer(self.revision, 1)
        require(self.replaces == (self.revision - 1 if self.revision > 1 else None)
                and (self.replaces is None or type(self.replaces) is int), "archive_revision")
        integer(self.occurred)
        integer(self.available_at, self.occurred)
        if self.valid_until is not None:
            integer(self.valid_until, self.occurred + 1)
        require(type(self.confidence) in (int, float) and isfinite(self.confidence)
                and 0 <= self.confidence <= 1, "archive_confidence")
        if self.kind in ("unknown", "withdrawn"):
            require(self.value is None, "archive_novalue")
        else:
            require(type(self.value) is str and self.value.isprintable() and self.value.strip()
                    and len(self.value.encode()) <= 512, "archive_value")
        if self.kind == "withdrawn":
            require(self.confidence == 0, "archive_withdrawn")
        if self.kind == "expected":
            require(self.valid_until is not None, "archive_expected_window")
        if self.field == "phase" and self.value is not None:
            require(self.value in ("resolved", "declined", "reopened"), "archive_phase")

    @property
    def label(self):
        return f"{self.topic}/{self.field}"

    @property
    def coordinate(self):
        return (self.source, self.handle)


@dataclass(frozen=True)
class SourceVersion:
    source: str
    handle: str
    revision: int
    origin: str
    reviewed_digest: str


@dataclass(frozen=True)
class Archive:
    identity: str
    subject: str
    scope: str
    as_of: int
    records: tuple[HistoricalClaim, ...]
    fingerprint: str

    @classmethod
    def decode(cls, raw):
        require(type(raw) is bytes and 0 < len(raw) <= MAX_BYTES, "archive_size")

        def unique(pairs):
            output = {}
            for k, v in pairs:
                require(k not in output, "archive_duplicate_key")
                output[k] = v
            return output

        try:
            data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
            require(type(data) is dict and set(data) == {
                "schema", "identity", "subject", "scope", "as_of", "records"
            } and data["schema"] == SCHEMA, "archive_schema")
            uid(data["identity"])
            name(data["subject"], 120)
            name(data["scope"], 120)
            integer(data["as_of"])
            items = data["records"]
            require(type(items) is list and len(items) <= MAX_RECORDS, "archive_records")
            schema = {field.name for field in fields(HistoricalClaim)}
            require(all(type(row) is dict and set(row) == schema for row in items), "archive_record_schema")
            records = tuple(HistoricalClaim(**item) for item in items)
            latest = {}
            for row in records:
                require(row.available_at <= data["as_of"], "archive_future_review")
                before = latest.get(row.coordinate)
                if before:
                    require(before.revision == row.replaces and before.available_at <= row.available_at
                            and row.label == before.label
                            and before.kind != "withdrawn", "archive_history_order")
                latest[row.coordinate] = row
            return cls(data["identity"], data["subject"], data["scope"], data["as_of"],
                       tuple(latest.values()), sha256(raw).hexdigest())
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
            raise Rejected("archive_invalid") from None


@dataclass(frozen=True)
class Permit:
    """Descriptor supplied by the host's independent existing consent verifier.

    Packet contents cannot create this authority. The verifier is mandatory
    on every mount and every read.
    """
    consent: str
    identity: str
    subject: str
    scope: str
    thread: str
    domain: str
    grant: str
    epoch: int
    generation: int
    until: int
    fingerprint: str
    channels_digest: str

    def __post_init__(self):
        name(self.consent, 120)
        for value in (self.identity, self.thread, self.grant):
            uid(value)
        name(self.scope, 120)
        name(self.subject, 120)
        require(self.domain in ("synthetic", "private"), "archive_domain")
        for value in (self.epoch, self.generation, self.until):
            integer(value, 1)
        digest(self.fingerprint)
        digest(self.channels_digest)

    @property
    def coordinate(self):
        return key("personal-migration", self.identity, self.subject, self.scope, self.thread, self.domain)

    @property
    def fence(self):
        return "personal.migration." + self.coordinate


def _owner(gate, permit):
    j = gate.j
    require(type(permit) is Permit and gate.controls.grant is gate.grant
            and j._owner == (j.instance, j.grant, j.epoch)
            and (j.control.root, j._domain, j.grant, j.epoch) ==
                (permit.identity, permit.domain, permit.grant, permit.epoch)
            and gate.grant.id == j.grant and gate.grant.mode == "active"
            and gate.grant.purpose == permit.domain and not gate.closing and not gate.draining,
            "archive_owner")
    gate.controls.check("monolith")
    t, w = Threads(j).get(permit.thread)
    require(set(t.domains + w.domains) == {permit.domain} and t.data["state"] != "archived"
            and not j.get("migration", permit.thread) and not j.get("followup", permit.thread),
            "archive_thread")
    if permit.domain == "private":
        require(gate.cwm is not None, "archive_private_host")
        gate.cwm.check()
    return t, w


def _admit(gate, permit, archive, verify):
    _owner(gate, permit)
    require(type(archive) is Archive and callable(verify)
            and (archive.identity, archive.subject, archive.scope, archive.fingerprint) ==
                (permit.identity, permit.subject, permit.scope, permit.fingerprint)
            and archive.as_of <= gate.j.clock() < permit.until, "archive_permit")
    try:
        approved = verify(permit)
    except Exception:
        raise Rejected("archive_consent") from None
    require(approved is True, "archive_consent")


def _record(permit, archive, state):
    return dict(schema=RECEIPT, grant=permit.grant, epoch=permit.epoch,
                thread=permit.thread, generation=permit.generation, until=permit.until,
                fingerprint=permit.fingerprint, binding=permit.channels_digest,
                as_of=archive.as_of, consent=key("migration-consent", permit.consent), state=state)


def _write(gate, permit, row, data):
    j = gate.j
    dependency = j.get("dependency", permit.fence)
    return j.emit("workspace.proposed", [
        change("cursor", permit.coordinate, row, data),
        change("dependency", permit.fence, dependency, {"generation": data["generation"]}),
    ], refs=[j.get("thread", permit.thread, required=True).ref],
       facts={"source": "personal_migration", "state": data["state"]})


def apply(gate, permit, raw, verify):
    """Bind an independently approved whole archive in one native transaction."""
    archive = Archive.decode(raw)
    j = gate.j
    with j._mutex:
        _admit(gate, permit, archive, verify)
        previous = j.get("cursor", permit.coordinate)
        data = _record(permit, archive, "mounted")
        if previous and previous.data == data:
            return previous.ref
        require((previous is None and permit.generation == 1) or
                (previous and permit.generation == previous.data["generation"] + 1
                 and archive.as_of >= previous.data["as_of"]
                 and (previous.data["state"] != "retired" or data["consent"] != previous.data["consent"])),
                "archive_mount_order")
        return _write(gate, permit, previous, data)


def retire(gate, permit, ref):
    """Retire only the exact mounted receipt, even if consent has since ended."""
    j = gate.j
    with j._mutex:
        _owner(gate, permit)
        current = j.get("cursor", permit.coordinate, required=True)
        require(current.data["fingerprint"] == permit.fingerprint
                and current.data["generation"] == permit.generation, "archive_retire")
        if current.data["state"] == "retired":
            require(uid(ref) in (current.ref, current.data["retired_mount"]), "archive_retire")
            return current.ref
        require(current.ref == uid(ref), "archive_retire")
        return _write(gate, permit, current, dict(current.data, state="retired", retired_mount=ref))


def verify_mount(gate, permit, archive, verify):
    j = gate.j
    with j._mutex:
        _admit(gate, permit, archive, verify)
        row = j.get("cursor", permit.coordinate, required=True)
        require(row.data == _record(permit, archive, "mounted"), "archive_stale_mount")
        event = j.events[row.ref]
        require(event["mode"] == "actual" and event["kind"] == "workspace.proposed"
                and (event["grant"], event["epoch"]) == (j.grant, j.epoch),
                "archive_mount_source")
        return archive, row.ref, gate.inbox.deps.snapshot((permit.fence,))


def preflight(path):
    with Path(path).open("rb") as f:
        archive = Archive.decode(f.read(MAX_BYTES + 1))
    return {"status": "structural_preflight", "fingerprint": archive.fingerprint,
            "sources": len({row.source for row in archive.records}),
            "records": len(archive.records), "kinds": sorted({row.kind for row in archive.records})}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Local validation without reading other paths or printing claim values")
    parser.add_argument("packet", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(preflight(args.packet), sort_keys=True))
    except (OSError, Rejected):
        print("personal archive preflight rejected", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
