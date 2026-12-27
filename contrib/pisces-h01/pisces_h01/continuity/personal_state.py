"""Time-indexed personal and concern views over explicitly bound Care sources.

The native Inbox owns revisions. The existing Care review and H03 board own
eligibility and presentation. This adapter is restricted to the synthetic
owner supported by CareReview. It holds coordinates, never personal values.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from math import isfinite

from ..codec import Rejected, hashed, key, name, parse, require, uid
from .care_candidate import (CareReview, HISTORY_MS, PURPOSE_FIELDS, REVIEW_SOURCE, SOURCE,
                             active, authority_coordinate)
from .cwm_observer_producer import SourceMapping
from .inbox import stream_fence
from .journal import parents
from .threads import Threads, note_live

DAY = 86_400_000
MAX_CHANNELS = 64
HISTORY = 4
FIELDS = frozenset(("situation", "activity", "goal", "constraint", "issue", "commitment",
                    "preference", "biography", "inference", "need", "expected", "outcome",
                    "phase", "importance", "progress", "helpability", "archive_miss"))
PHASES = {"resolved": "resolved", "declined": "paused", "reopened": None}
OUTCOMES = {"occurred", "covered_absent"}
FACTORS = {"importance", "progress", "helpability"}
ATTRIBUTION = {
    "biography": "care_card", "inference": "inference", "expected": "anticipation",
    "outcome": "covered_observation", "need": "unresolved_information",
    "importance": "assessment", "progress": "assessment", "helpability": "assessment",
}


@dataclass(frozen=True)
class Channel:
    topic: str
    field: str
    segment: str

    def __post_init__(self):
        name(self.topic, 80)
        name(self.segment, 160)
        require(self.field in FIELDS, "personal_field")

    @property
    def label(self):
        return f"{self.topic}/{self.field}"

    @property
    def stream(self):
        return key("segment", SOURCE, self.segment)


@dataclass(frozen=True)
class CwmChannel:
    """An already configured CWM source bound to one personal field."""
    topic: str
    field: str
    mapping: SourceMapping

    def __post_init__(self):
        name(self.topic, 80)
        require(self.field in ("situation", "activity", "constraint", "need")
                and type(self.mapping) is SourceMapping and self.mapping.domain == "synthetic"
                and self.mapping.source != SOURCE, "personal_cwm_channel")

    @property
    def label(self):
        return f"{self.topic}/{self.field}"

    @property
    def stream(self):
        return key("segment", self.mapping.source, self.mapping.segment)


@dataclass(frozen=True)
class Knowledge:
    ref: str
    revision: int
    observed: int
    occurred: int
    valid_until: int | None
    confidence: float
    category: str
    attribution: str
    value: str | None
    ended_at: int | None = None
    source_refs: tuple = ()


@dataclass(frozen=True)
class Concern:
    topic: str
    goal: str | None
    state: str
    priority: float
    refs: tuple
    unknown: tuple
    expectation: str | None


@dataclass(frozen=True)
class Projection:
    now: int
    knowledge: dict
    history: dict
    conflicts: dict
    concerns: dict
    thinking: dict


class PersonalState:
    """Trusted owner read adapter. Updates enter through native Inbox/Threads."""

    def __init__(self, gate, thread, subject, scope, channels, *, carry_history=False):
        self.g, self.j, self.thread = gate, gate.j, uid(thread)
        self.subject, self.scope = name(subject, 160), name(scope, 160)
        self.channels = tuple(channels)
        require(type(carry_history) is bool and (not carry_history or gate.care_review_epoch),
                "personal_history_review")
        self.carry_history = carry_history
        require(0 < len(self.channels) <= MAX_CHANNELS and
                all(type(c) is Channel or type(c) is CwmChannel and c.mapping.thread == self.thread
                    for c in self.channels) and
                len({c.label for c in self.channels}) == len({c.stream for c in self.channels}) ==
                len(self.channels), "personal_channels")

    def _check(self):
        g, j = self.g, self.j
        views = getattr(g, "subject_views", None)
        social = views is not None and views.permits(self.thread, self.subject, self.scope, self.channels)
        require((active(g) or social) and j._owner == (j.instance, j.grant, j.epoch)
                and not g.closing and not g.draining, "personal_owner")
        g.controls.check("monolith")
        thread, work = Threads(j).get(self.thread)
        require(set(thread.domains + work.domains) == {"synthetic"}
                and not j.get("migration", self.thread)
                and not j.get("followup", self.thread), "personal_thread")
        return thread, work

    def _knowledge(self, channel, row, now):
        j = self.j
        event = j.events[row.ref]
        detail = j.detail(row.ref)
        observation = row.data["observation"]
        require(event["kind"] == "inbox.ingested" and event["mode"] == "actual"
                and 0 < event["epoch"] <= j.epoch and event["instance"] == j.instance
                and set(event["domains"]) == {"synthetic"}
                and event["ingested"] <= now and 0 <= observation["occurred"] <= now
                and set(parents(event, detail)) == {j.control.root}, "personal_source")
        matched = [change for change in detail["changes"] if change["collection"] == "inbox"]
        require(len(matched) == 1 and matched[0]["data"] == row.data
                and observation["source"] == SOURCE and observation["segment"] == channel.segment
                and observation["domain"] == "synthetic" and observation["threads"] == [self.thread]
                and not observation["refs"] and not observation["effects"], "personal_binding")
        phase = observation["phase"]
        common = dict(ref=row.ref, revision=observation["revision"], observed=event["ingested"],
                      occurred=observation["occurred"], valid_until=None, confidence=0,
                      attribution=ATTRIBUTION.get(channel.field, "self_report"), value=None)
        if phase == "deleted":
            return Knowledge(**common, category="withdrawn", ended_at=event["ingested"])
        if phase not in ("final", "edited") or observation["coverage"] != "covered":
            return Knowledge(**common, category="unknown")
        packet = parse(observation["content"], 8192)
        require(type(packet) is dict and set(packet) == {"schema", "sample"}
                and packet["schema"] == "pisces.care.synthetic-observation/1", "personal_packet")
        sample = packet["sample"]
        require(type(sample) is dict and
                set(sample) == {"subject", "scope", "key", "value", "valid_until", "confidence"}
                and (sample["subject"], sample["scope"], sample["key"]) ==
                (self.subject, self.scope, channel.label), "personal_sample")
        value, expiry, confidence = sample["value"], sample["valid_until"], sample["confidence"]
        require((value is None or type(value) is str and 0 < len(value) <= 4096 and value.isprintable())
                and (expiry is None or type(expiry) is int and expiry > common["occurred"])
                and type(confidence) in (int, float) and isfinite(confidence) and 0 <= confidence <= 1,
                "personal_sample")
        if channel.field == "phase":
            require(value in PHASES and expiry is None, "personal_phase")
        if channel.field == "outcome":
            require(value in OUTCOMES and confidence == 1 and expiry is None, "personal_outcome")
        if channel.field in FACTORS:
            require(value is not None and 0 <= float(value) <= 1, "personal_factor")
        common.update(value=value, valid_until=expiry, confidence=confidence)
        if channel.field == "archive_miss" or value is None:
            return Knowledge(**common, category="unknown")
        if channel.field == "expected":
            require(expiry is not None, "personal_expected_window")
            return Knowledge(**common, category="expected")
        if expiry is not None and expiry <= now:
            return Knowledge(**common, category="historical", ended_at=expiry)
        category = {"biography": "historical", "inference": "inference"}.get(channel.field, "current")
        return Knowledge(**common, category=category)

    def _channel(self, channel, now, cutoff):
        j, deps = self.j, self.g.inbox.deps
        fence = stream_fence(channel.stream)
        require(deps.valid(deps.snapshot((fence,))), "personal_pending")
        head = j.get("stream", channel.stream)
        if not head:
            return None, ()
        row = j.get("inbox", head.data["id"], required=True)
        latest = self._knowledge(channel, row, now)
        if latest.category == "withdrawn" or latest.category == "unknown" and not latest.confidence:
            return latest, ()
        projected, prior = None, []
        end = None
        for _ in range(HISTORY + 1):
            item = self._knowledge(channel, row, now)
            if cutoff is None or item.observed <= cutoff:
                if projected is None:
                    projected = item
                elif item.value is not None:
                    prior.append(replace(item, category="historical",
                                         ended_at=min(end, item.ended_at or end)))
            end = item.observed
            previous = row.data["previous"]
            if not previous:
                break
            row = j.get("inbox", previous, required=True)
        return projected, tuple(prior)

    def _cwm_record(self, channel, row, now):
        j = self.j
        m = channel.mapping
        event = j.events[row.ref]
        detail = j.detail(row.ref)
        o = row.data["observation"]
        changes = [c for c in detail["changes"] if c["collection"] == "inbox"]
        require(event["kind"] == "inbox.ingested" and event["mode"] == "actual"
                and event["epoch"] == j.epoch and event["grant"] == j.grant
                and set(event["domains"]) == {"synthetic"} and event["ingested"] <= now
                and 0 <= o["occurred"] <= now and len(changes) == 1 and changes[0]["data"] == row.data
                and o["source"] == m.source and o["segment"] == m.segment and o["domain"] == m.domain
                and o["threads"] == [self.thread] and o["effects"] == [m.effect]
                and parents(event, detail) == o["refs"] and o["phase"] in ("final", "edited"),
                "personal_cwm_source")
        data = parse(o["content"], 4096)
        require(data["kind"] == "instrumented_observation" and data["object"] == m.object
                and data["status"] in ("observed_snapshot", "snapshot_invalidated"), "personal_cwm_notice")
        value = data.get("rule")
        current = data["status"] == "observed_snapshot"
        require(not current or type(value) is str and 0 < len(value) <= 256 and value.isprintable(),
                "personal_cwm_rule")
        return Knowledge(row.ref, o["revision"], event["ingested"], o["occurred"], None,
                         1.0 if current else 0., "current" if current else "unknown",
                         "cwm_observation", value, source_refs=tuple(o["refs"]))

    def _cwm_channel(self, channel, now):
        from .cwm_observer_producer import _current
        from .cwm_scope import reading
        j, deps = self.j, self.g.inbox.deps
        deps.snapshot((stream_fence(channel.stream), channel.mapping.effect))
        head = j.get("stream", channel.stream)
        if not head:
            return None, ()
        row = j.get("inbox", head.data["id"], required=True)
        item = self._cwm_record(channel, row, now)
        if item.category == "unknown":
            return item, ()
        with reading(j) as native:
            occurred, payload, coverage = _current(native, channel.mapping, item.source_refs)
        require((occurred, payload, coverage) == (item.occurred, row.data["observation"]["content"],
                                                 row.data["observation"]["coverage"]),
                "personal_cwm_current")
        prior = []
        end = item.observed
        while row.data["previous"] and len(prior) < HISTORY:
            row = j.get("inbox", row.data["previous"], required=True)
            old = self._cwm_record(channel, row, now)
            if old.category == "unknown":
                break
            prior.append(replace(old, category="historical", ended_at=end))
            end = old.observed
        return item, tuple(prior)

    def read(self, *, cutoff=None, fields=None, with_thinking=True):
        """Bounded current view. A replay cutoff never bypasses withdrawal.

        'fields' and 'cutoff' are lab ablation selectors on an already scoped
        owner. They do not change the grant or read additional sources.
        """
        j = self.j
        with j._mutex:
            thread, work = self._check()
            now = j.clock()
            require(cutoff is None or type(cutoff) is int and 0 <= cutoff <= now, "personal_cutoff")
            knowledge, history, pending = {}, {}, set()
            for channel in self.channels:
                if fields is not None and channel.field not in fields:
                    continue
                try:
                    if type(channel) is CwmChannel:
                        # Native belief reads use the current cursor; do not
                        # simulate a historical CWM snapshot by mixing times.
                        if cutoff is not None:
                            continue
                        item, trail = self._cwm_channel(channel, now)
                    else:
                        item, trail = self._channel(channel, now, cutoff)
                except (Rejected, KeyError, ValueError, TypeError):
                    pending.add(channel.topic)
                    continue
                if item:
                    knowledge[channel.label] = item
                if trail:
                    history[channel.label] = trail
            conflicts = {}
            for label, item in knowledge.items():
                topic, field = label.split("/")
                old = knowledge.get(f"{topic}/biography")
                if field == "preference" and item.category == "current" and old and old.category == "historical" and old.value != item.value:
                    conflicts[label] = (item.ref, old.ref)
            thinking = self._thinking(thread, work) if with_thinking else {}
            nominations = (concerns(knowledge, now, pending, carry_history=self.carry_history)
                           if thread.data["state"] != "archived" else {})
            return Projection(now, knowledge, history, conflicts, nominations, thinking)

    def _thinking(self, thread, work):
        from .cognitive_view import activity
        from .threads import workset_impression_stale
        j = self.j
        material = work.data["material"]
        pending = self.g.inbox.deps.pending
        current = (note_live(j, work.data, pending)
                   and self.g.inbox.deps.valid(work.data["versions"])
                   and not workset_impression_stale(j, work.data, pending))
        evidence = tuple(dict.fromkeys(
            ref for artifact in reversed(work.data["artifacts"]) for ref in artifact["evidence"]
            if ref in work.data["coverage"]
        ))
        # Known personal evidence must still be current. Retired inputs can
        # remain in the signed history without presenting their conclusions.
        from .grounded_motivation import observation
        def live(ref):
            event = j.events.get(ref)
            if not event:
                return False
            if event["kind"] != "inbox.ingested":
                return True
            hit = observation(j, ref, {"synthetic"}, allow_edits=True)
            if not hit:
                return False
            raw, _ = hit
            return stream_fence(key("segment", raw["source"], raw["segment"])) not in pending

        current = current and all(map(live, evidence))
        # Only the public workset, never a provider reasoning trace.
        focus, proofs = activity(j, self.thread)
        return dict(thread=self.thread, workset=work.ref, state=thread.data["state"],
                    activity=focus["state"], focused=focus["focus"], activity_refs=tuple(proofs),
                    goal=thread.data["goal"] if current else None, note=material.get("note") if current else None,
                    questions=tuple(material.get("questions", ())) if current else (),
                    unresolved=tuple(material.get("open", ())) if current else (),
                    next_action=thread.data["next_action"] if current else None,
                    evidence=evidence if current else ())

    def reviews(self):
        """Produce ordinary Care reviews. Existing Care decides currentness again."""
        with self.j._mutex:
            return self._reviews(self.read(with_thinking=False))

    def _reviews(self, view):
        j, g = self.j, self.g
        output = []
        for concern in sorted(view.concerns.values(), key=lambda c: (-c.priority, c.topic)):
            if concern.state != "active":
                continue
            # Review only current Care samples. Expired time windows remain
            # visible in the projection but never become authority.
            roots = [item for item in view.knowledge.values()
                     if item.ref in concern.refs and item.attribution != "cwm_observation"
                     and item.category not in ("historical", "withdrawn")
                     and (item.valid_until is None or item.valid_until > view.now)
                     and item.observed + (HISTORY_MS if self.carry_history else g.cfg.fresh_ms) > view.now
                     and (self.carry_history or
                          (j.events[item.ref]["grant"], j.events[item.ref]["epoch"]) == (j.grant, j.epoch))]
            if not roots:
                continue
            lifetime = HISTORY_MS if self.carry_history else g.cfg.fresh_ms
            expiry = min(item.observed + lifetime for item in roots)
            authority_ref = None
            if g.care_review_epoch:
                segment, _ = authority_coordinate(self.thread, self.subject, self.scope, concern.goal)
                head = j.get("stream", key("segment", REVIEW_SOURCE, segment))
                if not head:
                    continue
                authority_ref = head.ref
                if self.carry_history:
                    # The new review gives this thread a bounded opportunity
                    # to reassess current stream heads, not to renew facts.
                    expiry = min(expiry, j.events[authority_ref]["ingested"] + g.cfg.fresh_ms)
            if expiry <= view.now:
                continue
            hashes = []
            for item in roots:
                detail = j.detail(item.ref)
                entry, = [ch for ch in detail["changes"] if ch["collection"] == "inbox"]
                hashes.append(hashed(entry["data"]["observation"]["content"]))
            output.append(CareReview(self.thread, self.subject, self.scope, concern.goal,
                          tuple(item.ref for item in roots), tuple(hashes), concern.priority,
                          expiry, authority_ref, history=self.carry_history))
            if len(output) == 16:
                break
        return tuple(output)


def _expectation(expected, outcome, now):
    if not expected or expected.category != "expected":
        return None
    # An outcome from before this version's forecast cannot settle it.
    if outcome and outcome.category == "current" and outcome.occurred >= expected.occurred:
        if outcome.value == "occurred":
            return "delayed" if outcome.occurred > expected.valid_until else "occurred"
        if outcome.occurred >= expected.valid_until:
            return "covered_absent"
    return "unconfirmed" if now >= expected.valid_until else "expected"


def concerns(knowledge, now, held=(), *, carry_history=False):
    """Derive attention pressure, without choosing inquiry, searches or actions."""
    topics = defaultdict(dict)
    for label, item in knowledge.items():
        topic, field = label.split("/")
        topics[topic][field] = item
    out = {}
    for topic, items in topics.items():
        purpose = next((items[f] for f in PURPOSE_FIELDS if f in items), None)
        if not purpose:
            continue
        phase, needed = items.get("phase"), items.get("need")
        expected, outcome = items.get("expected"), items.get("outcome")
        timing = _expectation(expected, outcome, now)
        unknown = (f"{topic}/need",) if needed and needed.category == "unknown" else ()
        refs = tuple(item.ref for f, item in sorted(items.items()) if f not in ("archive_miss", "biography", "inference"))
        state = "long_term"
        priority = 0.0
        if topic in held or purpose.category in ("unknown", "withdrawn"):
            state = "withdrawn" if purpose.category == "withdrawn" else "held"
        elif phase and (phase.category != "current" or phase.value in ("resolved", "declined")):
            state = PHASES.get(phase.value) or "held"
        elif purpose.category == "current":
            factors = {field: float(items[field].value) for field in FACTORS
                       if field in items and items[field].category == "current"}
            changed = max(item.observed for f, item in items.items() if item.category == "current" or
                          f == "need" and item.category == "unknown")
            decay = HISTORY_MS if carry_history else DAY
            recency = max(0., 1 - (now - changed) / decay)
            importance = factors.get("importance", 0.5)
            helpability = factors.get("helpability", 0.5)
            urgency = 0.12 if timing == "covered_absent" else 0.05 if timing == "expected" else 0.
            priority = round(purpose.confidence * helpability *
                             (.35 * importance + .45 * recency + urgency + .1 * bool(unknown)) *
                             (1 - factors.get("progress", 0.)), 6)
            if priority >= .2 and (not carry_history or now - purpose.observed < HISTORY_MS):
                state = "active"
        out[topic] = Concern(topic, purpose.value, state, priority, refs, unknown, timing)
    return out
