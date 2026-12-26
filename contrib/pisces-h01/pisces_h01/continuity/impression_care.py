"""Restore scoped historical Care evidence into the existing native workspace.

The host selects coordinates, never a concern or a desired action. Only the
synthetic Care review owner can use this adapter. There is no migration write,
new authority, or read of archive files in this module.
"""
from dataclasses import dataclass, replace

from ..codec import canonical, hashed, key, require
from .care_candidate import KIND, MAX, REVIEW_SOURCE, SOURCE, active
from .grounded_motivation import observation
from .inbox import PendingRevision, stream_fence
from .personal_state import DAY, Channel, PersonalState
from .scope import withdrawal_key

FIELDS = frozenset(("biography", "expected", "outcome", "need", "phase"))
RECONSIDER_MS = 3 * DAY // 2
DEADLINE_MS = 2 * DAY
PROFILE_MS = 90 * DAY
MAX_CHANNELS = 40
MIN_PRIORITY = .2


@dataclass(frozen=True)
class ResumeScope:
    """Coordinates supplied by the trusted host; values stay in the Journal."""

    thread: str
    subject: str
    scope: str
    channels: tuple[Channel, ...]

    def coordinate(self):
        segment = key("care-resume", self.thread, self.subject, self.scope)
        return segment, "care.review." + segment

    def approval(self, journal, generation):
        return dict(schema="pisces.care.synthetic-resume/1", grant=journal.grant,
                    epoch=journal.epoch, thread=self.thread, subject=self.subject,
                    scope=self.scope, allowed=True, generation=generation,
                    coordinates=hashed(sorted((c.label, c.segment) for c in self.channels)))


def scoped_evidence(gate, raw):
    """Recognize only synthetic archive feeds named by the trusted owner."""
    if raw["source"] != SOURCE or raw["domain"] != "synthetic" or not active(gate):
        return False
    try:
        scopes = gate.care_reviews()
    except Exception:
        return False
    if type(scopes) is not tuple or len(scopes) > MAX:
        return False
    return any(type(scope) is ResumeScope and raw["threads"] == [scope.thread]
               and type(scope.channels) is tuple
               and any(type(channel) is Channel and raw["segment"] == channel.segment
                       for channel in scope.channels)
               for scope in scopes)


def _authorization(gate, scope, now):
    j = gate.j
    require(active(gate) and gate.care_review_epoch, "care_resume_disabled")
    segment, resource = scope.coordinate()
    stream = key("segment", REVIEW_SOURCE, segment)
    deps = gate.inbox.deps.snapshot((resource, stream_fence(stream)))
    head = j.get("stream", stream, required=True)
    signed = j.events[head.ref]
    live = observation(j, head.ref, {"synthetic"}, allow_edits=True)
    until = signed["ingested"] + gate.cfg.fresh_ms
    require(live and signed["mode"] == "actual" and
            (signed["grant"], signed["epoch"], signed["instance"]) == (j.grant, j.epoch, j.instance)
            and signed["ingested"] <= now < until and set(signed["domains"]) == {"synthetic"},
            "care_resume_authority")
    raw, parents = live
    require(raw["source"] == REVIEW_SOURCE and raw["segment"] == segment
            and raw["domain"] == "synthetic" and raw["threads"] == [scope.thread]
            and not raw["refs"] and raw["effects"] == [resource]
            and parents == {j.control.root} and 0 <= raw["occurred"] <= now
            and raw["content"] == canonical(scope.approval(j, raw["revision"])),
            "care_resume_binding")
    return head.ref, raw["revision"], until, deps


def _state(gate, scope, now):
    require(type(scope) is ResumeScope and type(scope.channels) is tuple
            and 0 < len(scope.channels) <= MAX_CHANNELS
            and all(type(c) is Channel and c.field in FIELDS for c in scope.channels),
            "care_resume_scope")
    approval = _authorization(gate, scope, now)
    state = PersonalState(gate, scope.thread, scope.subject, scope.scope, scope.channels)
    thread, _ = state._check()
    require(thread.data["state"] != "archived", "care_resume_archived")
    return state, approval


def restore(gate, scope):
    """Query an authorized archive view, including recently imported history."""
    j = gate.j
    with j._mutex:
        state, _ = _state(gate, scope, j.clock())
        view = state.read(with_thinking=False)
        knowledge = {label: replace(item, category="historical")
                     if item.category in ("current", "expected") else item
                     for label, item in view.knowledge.items()}
        return replace(view, knowledge=knowledge)


def _signal(items, now):
    profile, expected, outcome = (items.get(f) for f in ("biography", "expected", "outcome"))
    if not (profile and profile.category == "historical" and profile.confidence == 1
            and profile.value and 0 <= now - profile.occurred < PROFILE_MS
            and (profile.valid_until is None or now < profile.valid_until)
            and expected and expected.category == "expected" and expected.confidence == 1
            and expected.value and len(expected.value) <= 160
            and outcome and outcome.category == "current" and outcome.value == "covered_absent"
            and outcome.occurred >= expected.valid_until
            and outcome.observed >= expected.observed):
        return None
    until = min(outcome.occurred + RECONSIDER_MS, expected.valid_until + DEADLINE_MS,
                profile.occurred + PROFILE_MS, profile.valid_until or 2**53)
    if now >= until:
        return None
    phase = items.get("phase")
    if phase and (phase.category != "current" or phase.confidence != 1
                  or phase.value != "reopened" or phase.occurred > outcome.occurred):
        return None
    need = items.get("need")
    data = dict(need_state="unknown", basis="historical_covered_discrepancy")
    if need and need.category == "withdrawn":
        return None
    if (need and need.category == "current" and need.confidence == 1 and need.value
            and len(need.value) <= 160 and need.occurred >= expected.occurred
            and need.valid_until is not None and need.valid_until > now):
        data.update(need_state="reported", value=need.value)
        until = min(until, need.valid_until)
    # Pressure declines with time since the covered event. The clock alone
    # can never make a concern eligible. A supported draft costs less than a question.
    priority = (.73 if data["need_state"] == "reported" else .52) - .28 * (
        (now - outcome.occurred) / RECONSIDER_MS)
    priority = round(priority, 6)
    if priority < MIN_PRIORITY:
        return None
    return expected.value, until, priority, data


def wake_key(thread, refs):
    return key("care-wake", thread, *refs)


def wake_available(journal, attempt):
    claim = journal.get("access", attempt)
    return (claim is None or claim.data.get("retry_ready") is True
            and journal.events[claim.ref]["kind"] == "thread.dormant")


def nominations(board, scope, now):
    """Re-derive the exact candidate on every native admission check."""
    from .workspace import optional

    g, j = board.g, board.j
    with j._mutex:
        state, (auth, generation, expiry, base_deps) = _state(g, scope, now)
        view = state.read(with_thinking=False)
        topics = {}
        for channel in scope.channels:
            topics.setdefault(channel.topic, {})[channel.field] = channel
        rows = []
        for configured in topics.values():
            # A host cannot selectively omit the refusal or evidence streams.
            if configured.keys() != FIELDS:
                continue
            source_deps = {}
            items = {}
            for field, channel in configured.items():
                resources = (stream_fence(channel.stream),
                             withdrawal_key(SOURCE, channel.segment))
                # Validate missing streams too. A malformed or pending
                # correction to any chosen topic produces no nomination.
                try:
                    source_deps.update(g.inbox.deps.snapshot(resources))
                except PendingRevision:
                    break
                item = view.knowledge.get(channel.label)
                if j.get("stream", channel.stream) and not item:
                    break
                if item:
                    items[field] = item
            else:
                signal = _signal(items, now)
                if not signal:
                    continue
                label, until, priority, carried = signal
                sources = [items[f].ref for f in sorted(items)]
                if (j.get("thread", scope.thread, required=True).data["state"] == "dormant"
                        and not wake_available(j, wake_key(scope.thread, sources))):
                    continue
                refs = sources + [auth]
                proof = hashed([auth, refs, label, carried])
                changed = max(item.observed for item in items.values())
                data = dict(goal=label, carried=carried, authority_ref=auth,
                            authority_generation=generation, review_digest=proof)
                item = optional(KIND, data, refs, changed, priority)
                item.update(id=key("native-care-candidate", proof), target=scope.thread,
                            expires_at=min(expiry, until), care_dependency=base_deps | source_deps)
                rows.append(item)
        return rows
