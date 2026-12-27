"""Reader-scoped social context derived from the signed Care Inbox."""
from dataclasses import dataclass

from ..codec import Rejected, fields, key, name, parse, require, uid
from .care_candidate import SOURCE
from .inbox import stream_fence
from .personal_state import Channel, CwmChannel, PersonalState

KIND = "common_social_context"
SEGMENT_PREFIX = "sp0."
OPPORTUNITY = "sp0.opportunity"
OPPORTUNITY_SCHEMA = "pisces.sp0.opportunity/1"
INSTRUMENT = "sp0.instrument"
MODES = frozenset(("full", "no_history", "swapped_history", "instant", "rule"))
MAX_CLAIMS = 8
MAX_VALUE = 192


@dataclass(frozen=True)
class Binding:
    reader: str
    subject: str
    scope: str
    channels: tuple[Channel | CwmChannel, ...]

    def __post_init__(self):
        uid(self.reader)
        name(self.subject, 80)
        name(self.scope, 80)
        require(0 < len(self.channels) <= 32 and all(
            type(channel) is Channel and channel.segment.startswith(SEGMENT_PREFIX)
            or type(channel) is CwmChannel and channel.mapping.source == INSTRUMENT
            and channel.mapping.thread == self.reader and channel.mapping.segment.startswith(SEGMENT_PREFIX)
            for channel in self.channels), "social_channels")


def reserved(observation):
    return observation["source"] in (SOURCE, INSTRUMENT) and observation["segment"].startswith(SEGMENT_PREFIX)


def check_claims(rows):
    """Compare exact current instrument witnesses without replacing a report."""
    instruments = [(ref, item) for ref, item in rows if item["attribution"] == "cwm_observation"
                   and item["category"] == "current" and item["value"] is not None]
    checked = []
    for ref, item in rows:
        if item["attribution"] == "self_report" and item["category"] == "current":
            applicable = [(witness, prior["value"]) for witness, prior in instruments
                          if (prior["topic"], prior["field"]) == (item["topic"], item["field"])
                          and prior["occurred"] >= item["occurred"]]
            if len(applicable) == 1:
                witness, value = applicable[0]
                agrees = item["value"] == value
                item = dict(item, witness=witness, agreement="corroborated" if agrees else "contradicted",
                            confidence=item["confidence"] if agrees else min(item["confidence"], .25))
        checked.append((ref, item))
    return checked


class SubjectViews:
    """Trusted opt-in binding. All values are reread from the active Journal."""

    def __init__(self, gate, bindings, *, mode="full"):
        require(gate.common_attention and gate.cfg.common_projection and gate.j._domain == "synthetic"
                and gate.grant.purpose == "synthetic" and not gate.grant.paired_dm
                and gate.j.control.cfg["identity_scope"] == "informed_test"
                and all(provider.external is False for provider in gate.providers.values())
                and mode in MODES and gate.subject_views is None, "social_scope")
        bindings = tuple(bindings)
        require(0 < len(bindings) <= 16 and all(type(binding) is Binding for binding in bindings)
                and len({(binding.reader, binding.subject) for binding in bindings}) == len(bindings),
                "social_bindings")
        self.gate, self.bindings, self.mode = gate, bindings, mode
        self.readers = tuple(sorted({binding.reader for binding in bindings}))
        gate.subject_views = self

    def permits(self, reader, subject, scope, channels):
        return any((binding.reader, binding.subject, binding.scope, binding.channels) ==
                   (reader, subject, scope, channels) for binding in self.bindings)

    def current_opportunity(self, reader):
        j = self.gate.j
        stream = key("segment", OPPORTUNITY, reader)
        if stream_fence(stream) in self.gate.inbox.deps.pending:
            return None
        head = j.get("stream", stream)
        if not head or head.data["phase"] not in ("final", "edited"):
            return None
        row = j.get("inbox", head.data["id"], required=True)
        observation = row.data["observation"]
        if observation["threads"] == [reader] and tuple(row.domains) == ("synthetic",):
            return row
        return None

    def claims(self, reader, floor):
        g = self.gate
        rows = []
        for binding in self.bindings:
            if binding.reader != reader:
                continue
            state = PersonalState(g, reader, binding.subject, binding.scope, binding.channels).read(with_thinking=False)
            for label, item in state.knowledge.items():
                if item.category not in ("current", "inference", "withdrawn", "unknown"):
                    continue
                topic, field = label.rsplit("/", 1)
                boundary = item.category == "withdrawn" or (field, item.value) in (
                    ("phase", "declined"), ("constraint", "revoked"))
                historical_control = self.mode in ("no_history", "instant", "rule") and item.observed < floor
                if historical_control and not boundary:
                    continue
                display_subject = binding.subject
                if (self.mode == "swapped_history" and item.observed < floor and field in ("situation", "preference")
                        and item.category in ("current", "inference")):
                    display_subject = {"user": "peer", "peer": "user"}.get(binding.subject, binding.subject)
                value = item.value if item.value is None or len(item.value) <= MAX_VALUE else None
                category = item.category if item.value == value else "unknown"
                if historical_control:
                    # Maintain the effective prohibition without presenting
                    # the previous statement that established it.
                    category, value = "withdrawn", None
                rows.append((item.ref, dict(subject=display_subject, scope=binding.scope,
                    topic=topic, field=field, category=category, attribution=item.attribution,
                    value=value, confidence=item.confidence if category != "unknown" else 0,
                    observed=item.observed, occurred=item.occurred)))
        # Changes to a refusal, commitment, or permission should survive the
        # short view before optional background preferences use capacity.
        rows.sort(key=lambda row: (row[1]["field"] not in ("phase", "constraint", "commitment")
                                   and row[1]["attribution"] != "cwm_observation",
                                   -row[1]["observed"], row[1]["subject"], row[1]["topic"], row[1]["field"]))
        return rows[:MAX_CLAIMS]

    def candidate(self, reader):
        from .workspace import optional

        if self.mode == "instant" or reader not in self.readers:
            return None
        j = self.gate.j
        with j._mutex:
            pulse = self.current_opportunity(reader)
            if pulse is None:
                return None
            floor = j.events[pulse.ref]["ingested"]
            try:
                opportunity = fields(parse(pulse.data["observation"]["content"].encode(), 512),
                                     ("schema", "subject", "topic", "intent"))
                require(opportunity["schema"] == OPPORTUNITY_SCHEMA and opportunity["intent"] in (
                    "preference", "perspective", "activity", "commitment", "boundary", "resume", "verification"),
                    "social_opportunity")
                name(opportunity["subject"], 80)
                name(opportunity["topic"], 80)
                rows = check_claims(self.claims(reader, floor))
            except (Rejected, KeyError):
                return None
            refs = list(dict.fromkeys([pulse.ref, *(ref for ref, _ in rows)]))
            claims = []
            for ref, claim in rows:
                claim = dict(claim, source=refs.index(ref))
                if "witness" in claim:
                    claim["witness"] = refs.index(claim["witness"])
                claims.append(claim)
            body = dict(opportunity=opportunity, claims=claims)
            priority = .96 if any(claim["field"] in ("phase", "constraint", "commitment") for _, claim in rows) else .9
            item = optional(KIND, body, refs, floor, priority)
            return dict(item, id=key("social-reader", reader), target=reader)


def current(gate, item, reader=None):
    views = gate.subject_views
    target = item["target"]
    if views is None or reader not in (None, target):
        return False
    fresh = views.candidate(target)
    return bool(fresh and fresh["refs"] == item["refs"] and fresh["_data"] == item["data"])
