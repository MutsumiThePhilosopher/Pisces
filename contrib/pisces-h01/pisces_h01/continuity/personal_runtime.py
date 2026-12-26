"""Read the mounted archive and independently current native streams on demand."""
from dataclasses import asdict, dataclass, field, replace

from ..codec import Rejected, hashed, key, name, parse, require, uid
from .cwm_observer_producer import SourceMapping
from .inbox import stream_fence
from .journal import integer, parents
from .longitudinal_care import derive
from .personal_migration import Archive, Permit, SourceVersion, apply, verify_mount
from .personal_state import Channel, Knowledge, PersonalState
from .scope import withdrawal_key


@dataclass(frozen=True)
class CwmField:
    topic: str
    field: str
    mapping: SourceMapping

    def __post_init__(self):
        name(self.topic, 120)
        require(self.field in ("situation", "activity", "constraint", "need")
                and type(self.mapping) is SourceMapping, "archive_cwm_field")

    @property
    def label(self):
        return f"{self.topic}/{self.field}"


@dataclass(frozen=True)
class PairedField:
    """A host-reviewed value tied to the exact already admitted owner message."""
    topic: str
    field: str
    inbox_id: str
    value: str = field(repr=False)
    valid_until: int
    carry: bool = False

    def __post_init__(self):
        name(self.topic, 120)
        uid(self.inbox_id)
        require(self.field in ("situation", "activity", "constraint", "need", "preference",
                               "goal", "commitment", "phase")
                and type(self.value) is str and self.value.strip() and self.value.isprintable()
                and len(self.value.encode()) <= 512 and type(self.carry) is bool, "archive_paired_field")
        if self.field == "phase":
            require(self.value in ("declined", "resolved", "reopened"), "archive_paired_phase")
        integer(self.valid_until, 1)

    @property
    def label(self):
        return f"{self.topic}/{self.field}"


def binding_digest(channels):
    bindings = []
    for channel in channels:
        data = asdict(channel)
        if type(channel) is PairedField and not channel.carry:
            # Existing permits for ordinary paired fields keep the original digest.
            del data["carry"]
        bindings.append((type(channel).__name__, data))
    return hashed(bindings)


@dataclass(frozen=True)
class MountedProfile:
    """The existing operator supplies both local proof checks.

    verify checks the independently approved permit. source_current confirms
    the canonical reviewed digest against the currently allowed source head.
    Neither callback is a provider or a tool available to the model.
    """
    permit: Permit
    raw: bytes = field(repr=False)
    channels: tuple
    verify: object
    source_current: object
    archive: Archive = field(init=False, repr=False)

    def __post_init__(self):
        require(type(self.permit) is Permit and type(self.channels) is tuple
                and len(self.channels) <= 64 and callable(self.verify) and callable(self.source_current),
                "archive_profile")
        require(all(type(c) is Channel and self.permit.domain == "synthetic" or
                    type(c) is CwmField and
                    (c.mapping.thread, c.mapping.domain) == (self.permit.thread, self.permit.domain)
                    or type(c) is PairedField and self.permit.domain == "private"
                    for c in self.channels), "archive_binding_domain")
        require(len({c.label for c in self.channels}) == len(self.channels)
                and binding_digest(self.channels) == self.permit.channels_digest, "archive_binding")
        object.__setattr__(self, "archive", Archive.decode(self.raw))


@dataclass(frozen=True)
class State:
    now: int
    archive_ref: str
    historical: dict
    live: dict
    unavailable: tuple
    conflicts: dict
    concerns: dict
    dependencies: dict

    @property
    def current_facts(self):
        return {label: item for label, item in self.live.items() if item.category == "current"}


@dataclass(frozen=True)
class ApprovedLabels:
    """Separate host authorization for exact alias text and the derived alert."""
    profile: MountedProfile
    labels: tuple
    until: int
    verify: object

    def __post_init__(self):
        require(type(self.profile) is MountedProfile and self.profile.permit.domain == "private"
                and type(self.labels) is tuple and 0 < len(self.labels) <= 16
                and all(type(pair) is tuple and len(pair) == 2 for pair in self.labels)
                and callable(self.verify), "archive_label_scope")
        integer(self.until, 1, self.profile.permit.until)
        for topic, label in self.labels:
            name(topic, 120)
            require(type(label) is str and label.strip() and label.isprintable() and len(label) <= 80,
                    "archive_label")
        require(len(dict(self.labels)) == len(self.labels), "archive_label_duplicate")

    def available(self, gate):
        if not (gate.grant.research_inbox and gate.common_attention and gate.cfg.common_projection
                and gate.j.clock() < self.until):
            return False
        try:
            # Only the already granted host may verify this separate disclosure.
            return self.verify(self.profile.permit, self.labels, self.until) is True
        except Exception:
            return False


def start(gate, profile, *, labels=None):
    """Existing trusted host entry point. Model presentation is separately opt-in."""
    require(type(profile) is MountedProfile, "archive_profile")
    if labels is not None:
        require(type(labels) is ApprovedLabels and labels.profile is profile and labels.available(gate),
                "archive_label_scope")
    apply(gate, profile.permit, profile.raw, profile.verify)
    state = read(gate, profile)
    gate.personal_archive_labels = labels
    return state


def source_version(claim):
    return SourceVersion(claim.source, claim.handle, claim.revision, claim.origin, hashed(asdict(claim)))


def _verified_current_cwm(gate, binding, now):
    from .cwm_observer_producer import _assert_owner, _current
    from .cwm_scope import reading
    m, j = binding.mapping, gate.j
    _assert_owner(gate, m)
    stream = key("segment", m.source, m.segment)
    versions = gate.inbox.deps.snapshot((stream_fence(stream), m.effect,
                                        withdrawal_key(m.source, m.segment)))
    head = j.get("stream", stream, required=True)
    row = j.get("inbox", head.data["id"], required=True)
    event = j.events[row.ref]
    detail = j.detail(row.ref)
    raw = row.data["observation"]
    require(event["kind"] == "inbox.ingested" and event["mode"] == "actual"
            and (event["grant"], event["epoch"]) == (j.grant, j.epoch)
            and set(event["domains"]) == {m.domain} and event["ingested"] <= now
            and raw["source"] == m.source and raw["segment"] == m.segment and raw["domain"] == m.domain
            and raw["threads"] == [m.thread] and raw["effects"] == [m.effect]
            and raw["phase"] in ("final", "edited") and parents(event, detail) == raw["refs"],
            "archive_current_source")
    data = parse(raw["content"], 4096)
    require(data["kind"] == "instrumented_observation" and data["object"] == m.object,
            "archive_current_cwm")
    current = data["status"] == "observed_snapshot"
    if current:
        if m.domain == "private":
            require(gate.cwm.visible(row), "archive_current_cwm_scope")
        with reading(j) as r:
            require(_current(r, m, tuple(raw["refs"])) ==
                    (raw["occurred"], raw["content"], raw["coverage"]), "archive_current_cwm_exact")
    else:
        require(data["status"] == "snapshot_invalidated", "archive_current_cwm_unknown")
    require(gate.inbox.deps.valid(versions), "archive_current_revision")
    return Knowledge(row.ref, raw["revision"], event["ingested"], raw["occurred"], None,
                     1. if current else 0., "current" if current else "unknown",
                     "cwm_observation", data["rule"] if current else None,
                     source_refs=tuple(raw["refs"])), versions


def _verified_self_report(gate, binding, now):
    from .feedback import received
    j = gate.j
    gate.cwm.check()
    row = j.get("inbox", binding.inbox_id, required=True)
    event = j.events[row.ref]
    obs = row.data["observation"]
    stream = key("segment", "paired.dm", obs["segment"])
    versions = gate.inbox.deps.snapshot((stream_fence(stream),
                                        withdrawal_key("paired.dm", obs["segment"])))
    same_owner = (event["grant"], event["epoch"]) == (j.grant, j.epoch)
    # Cold carry is a separate signed-scope binding on the new mount. The old
    # receipt still has to be the exact live head of this same verified pair.
    carried = (binding.carry and event["epoch"] < j.epoch
               and now - obs["occurred"] < gate.cfg.fresh_ms)
    require(received(j, binding.inbox_id, row, gate.compiler.pair_digest, True)
            and event["kind"] == "inbox.ingested" and event["mode"] == "actual"
            and (same_owner or carried)
            and set(event["domains"]) == {"private", "slack"}
            and 0 <= obs["occurred"] <= event["ingested"] <= now < binding.valid_until
            and parents(event, j.detail(row.ref)) == obs["refs"], "archive_current_self_report")
    category = "historical" if carried and binding.field == "phase" else "current"
    return Knowledge(row.ref, obs["revision"], event["ingested"], obs["occurred"],
                     binding.valid_until, 1., category, "self_report", binding.value,
                     source_refs=tuple(obs["refs"])), versions


def _live(gate, profile, now):
    j, p = gate.j, profile.permit
    typed = [c for c in profile.channels if type(c) is Channel]
    reader = PersonalState(gate, p.thread, p.subject, p.scope, typed) if typed else None
    if reader:
        reader._check()
    live, versions, held = {}, {}, set()
    for c in profile.channels:
        try:
            if type(c) is CwmField:
                item, deps = _verified_current_cwm(gate, c, now)
            elif type(c) is PairedField:
                item, deps = _verified_self_report(gate, c, now)
            else:
                deps = gate.inbox.deps.snapshot((stream_fence(c.stream),))
                item, _ = reader._channel(c, now, None)
                if item and j.events[item.ref]["epoch"] != j.epoch:
                    # A signed past decision may keep suppressing an old concern without
                    # treating any prior-owner claim as a new current fact.
                    item = replace(item, category="historical") if c.field == "phase" else None
            if item:
                if c.label.endswith("/phase") and item.category in ("unknown", "withdrawn"):
                    held.add(c.topic)
                stale = now - item.occurred >= gate.cfg.fresh_ms
                if stale and c.field != "phase" and item.category in ("current", "expected"):
                    item = replace(item, category="historical")
                live[c.label] = item
            versions.update(deps)
        except (Rejected, KeyError, TypeError, ValueError):
            held.add(c.topic)
    return live, versions, held


def read(gate, profile):
    """Reconstruct a local view. Past claims never enter the current-facts map."""
    require(type(profile) is MountedProfile, "archive_profile")
    j = gate.j
    with j._mutex:
        archive, ref, fenced = verify_mount(gate, profile.permit, profile.archive, profile.verify)
        live, live_versions, held = _live(gate, profile, j.clock())
    # The source service is a trusted local adapter and may perform I/O.
    # Recheck ownership and native fences after that read, before using any value.
    historical, unavailable = {}, []
    for item in archive.records:
        version = source_version(item)
        try:
            allowed = profile.source_current(version) is True
        except Exception:
            allowed = False
        if not allowed:
            unavailable.append(version)
            held.add(item.topic)
        elif item.kind == "withdrawn":
            if item.field == "phase":
                held.add(item.topic)
        else:
            historical.setdefault(item.label, []).append(item)
    with j._mutex:
        _, current, _ = verify_mount(gate, profile.permit, profile.archive, profile.verify)
        require(current == ref and gate.inbox.deps.valid(fenced | live_versions), "archive_stale_read")
        now = j.clock()
        for label, item in list(live.items()):
            if (not label.endswith("/phase") and item.category in ("current", "expected")
                    and (now - item.occurred >= gate.cfg.fresh_ms
                         or item.valid_until is not None and now >= item.valid_until)):
                live[label] = replace(item, category="historical")
        conflicts = {}
        for label, items in historical.items():
            candidate = live.get(label)
            reports = [item for item in items if item.kind in ("self_report", "observed", "impression")]
            if candidate and candidate.category == "current" and reports:
                latest = max(reports, key=lambda h: (h.occurred, h.available_at, h.source, h.handle))
                if latest.value != candidate.value:
                    conflicts[label] = (source_version(latest), candidate.ref)
        concerns = derive((item for group in historical.values() for item in group),
                          live, now, held)
        return State(now, ref, {k: tuple(v) for k, v in historical.items()}, live,
                     tuple(unavailable), conflicts, concerns, fenced | live_versions)


def nominations(board, profile, now, *, labels=None):
    """One existing Care lane. Private packets only carry independently approved aliases."""
    from .care_candidate import KIND
    from .workspace import optional

    private = profile.permit.domain == "private"
    if private and not (type(labels) is ApprovedLabels
                        and labels.profile is profile and labels.available(board.g)):
        return []
    display = dict(labels.labels) if private else {}
    view = read(board.g, profile)
    rows = []
    for concern in view.concerns.values():
        if concern.state != "active" or private and concern.topic not in display:
            continue
        refs = [concern.current_ref, view.archive_ref]
        proof = hashed([refs, concern.topic, concern.support])
        gap = view.live[concern.topic + "/need"]
        carried = dict(basis="migrated_current_gap", need_state="unknown")
        if private:
            data = dict(opportunity=display[concern.topic], review_digest=proof,
                        authority_ref=view.archive_ref, authority_generation=profile.permit.generation)
        else:
            if gap.category == "current" and gap.value and len(gap.value) <= 160:
                carried.update(need_state="reported", value=gap.value)
            data = dict(goal=concern.topic, review_digest=proof, authority_ref=view.archive_ref,
                        authority_generation=profile.permit.generation, carried=carried)
        item = optional(KIND, data, refs, concern.changed_at, concern.priority)
        item.update(id=key("native-care-candidate", proof), target=profile.permit.thread,
                    expires_at=min(profile.permit.until, concern.review_until,
                                   concern.changed_at + board.g.cfg.fresh_ms),
                    care_dependency=view.dependencies)
        if private:
            item["expires_at"] = min(item["expires_at"], labels.until)
        if now < item["expires_at"]:
            rows.append(item)
    return rows
