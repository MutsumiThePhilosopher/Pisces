"""Operator-only grants. A request cannot supply a role, ceiling or domain."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
import time
from typing import Literal

from .. import meter
from ..channel import DEFAULT_TOOL_SECONDS, MAX_TOOL_SECONDS
from ..limits import SHARED_OUTPUT, PAIRED_OUTPUT
from ..codec import Rejected, fields, flag, hashed, millis, name, one, require, uid
from . import DOMAINS, MODE, PROVIDERS, ROLES
from .journal import integer
from .scheduler import Scheduling

LEVELS = ("unsupported", "documented", "probed", "verified", "degraded")
MODES = {"codex": ("codex_ephemeral", "codex_session"),
         "deepseek": ("text", "tools")}
OPTIONAL = ("resume", "steer", "interrupt", "terminal_cancel", "persistent", "tools",
            "stream", "reasoning_history", "remote_cancel", "effort")
PUBLIC = frozenset(("public", "synthetic"))
PAIRED = ("private","workspace","slack","public")
MIXED = "paired.flash.1"
UNLIMITED = "unlimited"
OWL = "pisces.owl.monolith/1"
FLASH_MAX = 50
FLASH_OUTPUT = 4096
FLASH_LONG = 15000
FLASH_STREAMS = (FLASH_LONG,PAIRED_OUTPUT)
FLASH_MICRO = 10_000_000
EXTENDED_MICRO = 50_000_000
TERRA_TOTAL = 100_000_000
# A cold Terra call is held against the original total even for a larger
# output reserve. The upstream has no hard token-stop RPC.
TERRA_HOLD = 1_000_000


@dataclass(frozen=True)
class Backend:
    provider: str
    model: str
    mode: str
    limit: int
    domains: tuple
    roles: tuple = ROLES
    efforts: tuple = ("high", "max")
    buffer_seconds: int = 0
    checkpoint_seconds: int = 0
    max_input: int = 120_000
    max_output: int = 2048
    context_window: int | None = None
    minimum_interval_ms: int = 0
    cache_price: int | None = None
    input_price: int | None = None
    output_price: int | None = None
    tariff: str | None = None
    cost_cap: int | None = None

    def __post_init__(self):
        p = one(self.provider, PROVIDERS)
        one(self.mode, MODES[p])
        require(re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,63}", name(self.model)) and
                self.model.startswith("gpt-" if p == "codex" else "deepseek-"), "provider_model")
        integer(self.limit, 1, 180)
        integer(self.max_input, 512, 2**21)
        integer(self.max_output, 1, PAIRED_OUTPUT)
        require(self.max_output<=SHARED_OUTPUT or self.max_output==PAIRED_OUTPUT,
                "paired_output")
        if p=="deepseek" and self.max_output>10000:
            require(self.max_output in FLASH_STREAMS and self.model=="deepseek-flash"
                    and self.mode=="tools" and self.roles==("monolith",)
                    and self.buffer_seconds==450 and (self.max_input==65536 or self.target is not None)
                    and self.cost_cap==EXTENDED_MICRO and self.tariff and
                    self.tariff.startswith("CNY.peak."),"extended_flash_scope")
        if self.context_window is not None:
            integer(self.context_window, 1024, 2**24)
        integer(self.minimum_interval_ms, 0, 3_600_000)
        for items, options in [(self.roles, ROLES), (self.domains, DOMAINS),
                               (self.efforts, ("high", "max"))]:
            require(isinstance(items, tuple) and items and len(set(items)) == len(items)
                    and set(items) <= set(options), "backend_scope")
        require("unknown" not in self.domains, "unclassified")
        if p == "deepseek":
            # No arbitrary combination of sensitive domains or third-party model.
            # This profile is inert without the separately bound operator grant below.
            require(set(self.domains) <= PUBLIC or
                    self.domains==PAIRED and self.mode=="tools" and self.model=="deepseek-flash"
                    and self.roles==("monolith",) and
                    self.buffer_seconds==450 and (self.max_input==65536 or self.target is not None) and self.max_output in (FLASH_OUTPUT,*FLASH_STREAMS)
                    and self.cost_cap in (FLASH_MICRO,EXTENDED_MICRO) and self.tariff and self.tariff.startswith("CNY.peak."),
                    "new_provider_private")
        integer(self.buffer_seconds, 0, 10800)
        integer(self.checkpoint_seconds, 0, 86400)
        require(self.mode != "tools" or self.buffer_seconds, "protocol_buffer_denied")
        require(self.mode != "codex_session" or self.checkpoint_seconds, "rollout_denied")
        if self.input_price is not None or self.cost_cap is not None:
            require(p == "deepseek" and self.tariff, "verified_price_required")
            name(self.tariff)
            for x in (self.cache_price, self.input_price, self.output_price):
                integer(x, 0, 10**9)
            if self.cost_cap is not None:
                integer(self.cost_cap, 1)

    @property
    def target(self):
        # Legacy policies keep their original serialized body bounds and fingerprint.
        return getattr(self,"context_target_tokens",None)

    @property
    def wire_bytes(self):
        return meter.INPUT_FRAME if self.target else self.max_input

    def allows(self, domains, role):
        require(role in self.roles and domains and "unknown" not in domains
                and set(domains) <= set(self.domains), "export_denied")

    def price(self, incoming, outgoing, cached=0):
        """Integer millionths of a quoted currency, prices per million tokens. Round up."""
        if self.input_price is None:
            return None
        integer(cached, 0, incoming)
        return ((incoming-cached)*self.input_price + cached*self.cache_price
                + outgoing*self.output_price + 999_999)//1_000_000


@dataclass(frozen=True)
class Window(Backend):
    """A new signed capacity contract. max_input is a conservative token hold."""
    context_target_tokens: int = meter.TARGET
    context_schema: str = meter.VERSION
    verified_window_tokens: int | None = None
    # Separate from the permission to retain protocol material. No additional
    # time-based reset in a live session unless the operator explicitly asks.
    segment_age_seconds: int | None = None

    def __post_init__(self):
        super().__post_init__()
        require(self.context_schema==meter.VERSION and type(self.target) is int
                and (self.target in meter.TARGETS or self.provider=="codex" and self.target in meter.TERRA_PROFILES)
                and self.max_input==self.target,
                "context_profile")
        if self.verified_window_tokens is not None:
            integer(self.verified_window_tokens,self.max_output+1,2**24)
        if self.segment_age_seconds is not None:
            integer(self.segment_age_seconds,1,self.buffer_seconds)

    def measure(self,used,parts,output):
        return meter.allowance(self.target,self.provider,output,used,parts,
                               verified=self.verified_window_tokens)


def window(profile,target=meter.TARGET):
    # Only the trusted grant builder calls this for a fresh id. Never lift
    # an existing authorization while loading, replaying or validating it.
    params=asdict(profile)
    params.update(context_target_tokens=target,max_input=target)
    return Window(**params)


def selected(context):
    if context is None:
        return None
    fields(context,("schema",),("target_tokens",))
    target=context.get("target_tokens",meter.TARGET)
    require(context["schema"]==meter.VERSION and type(target) is int and target in meter.TARGETS,
            "context_profile")
    return target


_UNSPECIFIED_REST = object()


@dataclass(frozen=True)
class Grant:
    id: str
    until_ms: int
    duration_ms: int
    calls: int
    primary: str
    profiles: tuple
    mode: str = "off"
    purpose: str = "synthetic"
    policy_version: str = "v1"
    effort: str = "max"
    ordinary_effort: str = "high"
    receive: int = 2048
    ordinary_receive: int = 2048
    inactivity_ms: int = 63_000
    ordinary_inactivity_ms: int = 63_000
    max_outstanding: int = 1
    max_actions: int = 2
    rest_ms: int = _UNSPECIFIED_REST
    rounds: int = 1
    paired_dm: bool = False
    reply_parts: int = 1
    coalesce_ms: int = 0
    followups: bool = False
    initiative_limit: int | Literal["unlimited"] = 0
    steering: bool = False
    auxiliary: bool = False
    tool_seconds: int = DEFAULT_TOOL_SECONDS
    web_reads: int = 0
    scheduling: Scheduling = field(default_factory=Scheduling)
    # None is the original count-bound grant. Zero is an explicit money-only grant.
    flash_paid_micro: int | None = None
    terra_spent: int | None = None
    # Inbound transport policy, separate from the scheduling policy. A
    # change here must not erase the arbiter's accumulated service history.
    event_dm: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        uid(self.id)
        integer(self.until_ms, 1)
        integer(self.duration_ms, 1, 10800000)
        integer(self.calls, 1, 180)
        integer(self.rounds, 1, 36)
        integer(self.max_actions, 1, 4)
        integer(self.max_outstanding, 1, 1)
        one(self.mode, MODE)
        name(self.policy_version)
        one(self.purpose, ("synthetic", "private"))
        # Only newly constructed synthetic grants default to no rest.
        # A missing wire field always means the historical 300 s interval.
        if self.rest_ms is _UNSPECIFIED_REST:
            object.__setattr__(self, "rest_ms", 0 if self.purpose == "synthetic" else 300_000)
        integer(self.rest_ms, 0, 10800000)
        require(self.rest_ms == 0 or self.rest_ms >= 300_000, "range")
        integer(self.receive, 1, PAIRED_OUTPUT)
        integer(self.ordinary_receive, 1, 2048)
        integer(self.inactivity_ms, 1, 300000)
        integer(self.ordinary_inactivity_ms, 1, 63000)
        flag(self.paired_dm)
        flag(self.event_dm)
        flag(self.followups)
        integer(self.reply_parts, 1, 3)
        integer(self.coalesce_ms, 0, 5000)
        if self.initiative_limit != UNLIMITED:
            integer(self.initiative_limit, 0, 6)
        require(self.paired_dm or not (self.followups or self.initiative_limit or self.reply_parts>1),
                "unpaired")
        flag(self.steering)
        flag(self.auxiliary)
        require(not self.auxiliary or self.purpose=="synthetic", "operator_tool_grant")
        integer(self.tool_seconds, 1, MAX_TOOL_SECONDS)
        from ..public_read import MAX_READS
        if type(self) is not PublicGrant:
            integer(self.web_reads, 0, MAX_READS)
        require(type(self.scheduling) is Scheduling and type(self.profiles) is tuple
                and self.profiles and all(type(p) in (Backend,Window) for p in self.profiles), "grant")
        joined = self.research_inbox
        require(not self.scheduling.self_lab or self.purpose == "synthetic"
                and all(p.domains == ("synthetic",) for p in self.profiles), "self_lab_scope")
        require(joined or not self.scheduling.h02_dynamics or self.purpose=="synthetic" and not self.paired_dm
                and self.scheduling.image_cognition and self.scheduling.broadcast
                and len(self.profiles)==2 and all(set(p.domains)=={"synthetic"} for p in self.profiles),
                "h02_scope")
        require(joined or not self.scheduling.measured_routing or self.purpose=="synthetic"
                and self.scheduling.image_cognition and not self.paired_dm
                and all(set(p.domains)=={"synthetic"} for p in self.profiles),"measured_routing_scope")
        require(not self.scheduling.shared_mind or self.paired_dm,"shared_mind_scope")
        require(not self.event_dm or (self.paired_dm and not self.scheduling.unified_agency
                and not self.followups and not self.coalesce_ms), "event_dm_scope")
        require(joined or not self.scheduling.common_projection or self.purpose=="synthetic" and (not self.paired_dm or self.scheduling.shared_mind)
                and all(set(p.domains)<=PUBLIC for p in self.profiles),"common_projection_scope")
        require(joined or not (self.scheduling.common_projection and self.scheduling.image_recall)
                or (self.purpose=="synthetic" and self.paired_dm and self.scheduling.shared_mind
                    and len(self.profiles)==2 and all(set(p.domains)=={"synthetic"} for p in self.profiles)),
                "common_projection_scope")
        require(self.rest_ms or self.purpose=="synthetic" or
                self.managed_image and self.initiative_limit==UNLIMITED,"round_cadence")
        require(not self.scheduling.listen_when_idle or self.rest_ms == 0, "round_cadence")
        require(len(self.backends) == len(self.profiles) and self.primary in self.backends,
                "provider_binding")
        if max(self.receive,*(p.max_output for p in self.profiles))>SHARED_OUTPUT:
            require(self.policy_version==MIXED and self.terra_spent is not None
                    and self.receive==PAIRED_OUTPUT and self.effort=="max"
                    and all(p.max_output==self.receive for p in self.profiles)
                    and self.profiles[0].target in (meter.TARGET,*meter.TERRA_PROFILES)
                    and self.profiles[-1].target==meter.TARGET,"paired_output")
        if self.scheduling.image_cognition:
            require((self.purpose=="synthetic" and all(set(p.domains)<=PUBLIC for p in self.profiles))
                    or self.managed_image and self.purpose=="private"
                    and self.profiles[0].domains==PAIRED and self.profiles[0].model=="gpt-6.1-terra",
                    "image_cognition_scope")
        if any(b.target for b in self.profiles):
            targets=tuple(b.target for b in self.profiles)
            paired=(self.policy_version==MIXED and targets[0] in meter.TERRA_PROFILES and
                    targets[1:]==(meter.TARGET,))
            require((paired or all(n and n==targets[0] for n in targets)) and
                    self.scheduling.context_bytes==meter.INPUT_FRAME and
                    self.scheduling.workspace_tokens<=max(targets),"context_profile")
        if self.terra_spent is not None:
            require(self.flash_paid_micro is not None,"combined_budget")
            integer(self.terra_spent,0,TERRA_TOTAL-TERRA_HOLD)
        if self.flash_paid_micro is not None:
            require(self.policy_version==MIXED,"flash_authority")
            integer(self.flash_paid_micro,0,FLASH_MICRO if self.terra_spent is None else EXTENDED_MICRO)
        if self.initiative_limit == UNLIMITED:
            require(self.managed_image and self.mode=="active", "initiative_scope")
        if self.policy_version==MIXED:
            require(self.mode=="active" and self.primary=="codex" and self.paired_dm and
                    not self.steering and not self.auxiliary and
                    (not self.web_reads or type(self) is PublicGrant) and
                    tuple(self.backends)==("codex","deepseek") and
                    self.profiles[0].mode=="codex_ephemeral" and
                    self.profiles[0].limit==self.calls and
                    (self.initiative_limit==UNLIMITED or self.initiative_limit<=3),
                    "mixed_scope")
            from .providers.tariff import companion
            priced=self.flash_paid_micro is not None
            b=self.profiles[1]
            require(b==companion(self.calls if priced else b.limit,self.purpose,money=priced,
                                 extended=self.terra_spent is not None,output=b.max_output,
                                 target=b.target)
                    and self.profiles[0].domains==b.domains
                    and (b.max_output not in FLASH_STREAMS or self.receive==b.max_output and self.effort=="max"),"mixed_tariff")
            if priced:
                require(self.flash_paid_micro+b.price(b.max_input,b.max_output)<=b.cost_cap,
                        "flash_remaining")
        elif self.purpose != "synthetic":
            require(set(self.backends) == {"codex"} and self.backends["codex"].mode == "codex_ephemeral",
                    "unapproved_personal_route")
        elif "deepseek" in self.backends:
            require(set(self.backends["deepseek"].domains)<=PUBLIC,"new_provider_private")
        for e in (self.effort, self.ordinary_effort):
            one(e, ("high", "max"))
        for profile in self.profiles:
            require(profile.limit <= self.calls, "provider_limit")

    def permits_initiative(self, used):
        """Only an explicit paired grant may omit the cumulative group count."""
        integer(used)
        return self.initiative_limit == UNLIMITED or used < self.initiative_limit

    @property
    def managed_image(self):
        # This describes the shape of an eligible grant. The holder of the
        # private slot must additionally supply its exact signed operator terms.
        return (self.scheduling.image_cognition and self.scheduling.image_recall
                and self.policy_version==MIXED and self.terra_spent is not None
                and self.paired_dm and self.max_outstanding==1
                and (not self.web_reads or type(self) is PublicGrant)
                and all(p.max_output==self.receive and (p.target==meter.TARGET or
                        p.provider=="codex" and p.target in meter.TERRA_PROFILES) for p in self.profiles)
                and self.scheduling.background==3 and self.scheduling.broadcast
                and self.receive in FLASH_STREAMS and self.effort=="max")

    @property
    def research_inbox(self):
        """One exact, signed feature set. No independent paired experiment switches."""
        cfg = self.scheduling
        return (self.event_dm and not self.followups and not self.coalesce_ms
                and cfg.h02_dynamics and cfg.measured_routing and cfg.shared_mind
                and cfg.common_projection and not cfg.unified_agency
                and cfg.exploration and cfg.worksets and not cfg.h02_local_only
                and self.managed_image and not self.steering and not self.auxiliary
                and len(self.profiles)==2
                and (self.purpose=="private" and type(self) is PublicGrant
                     or self.purpose=="synthetic" and all(p.domains==("synthetic",) for p in self.profiles)))

    @property
    def native_history(self):
        return self.profiles[0].target is not None

    @property
    def backends(self):
        return {b.provider: b for b in self.profiles}

    @property
    def fingerprint(self):
        fields = asdict(self)
        if not self.event_dm:
            fields.pop("event_dm")
        if self.terra_spent is None:
            fields.pop("terra_spent")
        if self.flash_paid_micro is None:
            fields.pop("flash_paid_micro")
        # Checkpoints made before scoped outbound grants have these exact defaults.
        if not self.initiative_limit and not self.followups and self.reply_parts==1:
            for k in ("initiative_limit", "followups", "reply_parts"):
                fields.pop(k)
        if not self.coalesce_ms:
            fields.pop("coalesce_ms")
        fields["scheduling"] = self.scheduling.policy()
        if not self.scheduling.coalition_rank:
            fields["scheduling"].pop("coalition_rank")
        if not self.scheduling.image_cognition:
            fields["scheduling"].pop("image_cognition")
        if self.scheduling.image_recall:
            fields["scheduling"].pop("image_recall")
        return hashed(fields)

    def enabled_roles(self, backend):
        roles = self.backends[one(backend, self.backends)].roles
        if self.event_dm:
            return tuple(role for role in roles if role not in ("responder", "notes"))
        return roles

    def choices(self, backend, role):
        one(role, ROLES)
        b = self.backends[one(backend, self.backends)]
        require(role in self.enabled_roles(backend),
                "event_dm_scope" if self.event_dm and role in b.roles else "backend_role")
        reflective = role == "monolith"
        effort = self.effort if reflective else self.ordinary_effort
        one(effort, b.efforts, "unsupported_effort")
        return dict(effort=effort, receive=min(b.max_output,
                    self.receive if reflective else self.ordinary_receive),
                    inactivity_ms=self.inactivity_ms if reflective else self.ordinary_inactivity_ms)

    @classmethod
    def load(cls, obj):
        if cls is Grant and type(obj) is dict and "public_policy" in obj:
            cls = PublicGrant
        if cls is PublicGrant:
            require(type(obj) is dict and obj.get("web_reads")==UNLIMITED, "public_terms")
        fields(obj, ("id", "until_ms", "duration_ms", "calls", "primary", "profiles"),
               cls.__dataclass_fields__)
        require(type(obj["profiles"]) is list, "profiles")
        profiles = []
        for value in obj["profiles"]:
            kind=Window if type(value) is dict and "context_schema" in value else Backend
            fields(value, ("provider", "model", "mode", "limit", "domains"),
                   kind.__dataclass_fields__)
            if kind is Window:
                require("context_target_tokens" in value and "max_input" in value,"context_profile")
            b = dict(value)
            for attr in ("roles", "domains", "efforts"):
                if attr in b:
                    require(type(b[attr]) is list, "profile_array")
                    b[attr] = tuple(b[attr])
            profiles.append(kind(**b))
        cfg = obj.get("scheduling", {})
        fields(cfg, (), Scheduling.__dataclass_fields__)
        # A historic wire grant without the field implied the former cadence.
        # New grants serialize the explicit zero as part of their fingerprint.
        data=dict(obj, profiles=tuple(profiles), scheduling=Scheduling(**cfg))
        data.setdefault("rest_ms",300_000)
        return cls(**data)


class ScopedNativeEntryDeclined(Rejected):
    """Actual pre-launch native guard refused a signed scoped role."""
    def __init__(self, fence):
        super().__init__("role_stopped_before_native_entry")
        self.fence = fence


class NativeSelectionDeclined(Rejected):
    """Trusted native entry saw a signed local thread change before Launch."""
    def __init__(self, thread, ref):
        super().__init__("thread_changed_before_native_entry")
        self.thread,self.ref=thread,ref


class ScopedProjectionDeclined(Rejected):
    """Only emitted at a trusted projection admission check."""
    def __init__(self, fence):
        super().__init__("projection_role_stopped")
        self.fence = fence


PUBLIC_POLICY = "pisces.public-https/1"


@dataclass(frozen=True, kw_only=True)
class PublicGrant(Grant):
    """Separate wire shape. Old grants keep their exact fingerprints and network limits."""

    public_policy: str
    web_reads: Literal["unlimited"] = UNLIMITED

    def __post_init__(self):
        super().__post_init__()
        require(self.public_policy == PUBLIC_POLICY and self.web_reads == UNLIMITED
                and self.managed_image and self.purpose == "private"
                and self.mode == "active" and self.rest_ms == 0
                and self.initiative_limit == UNLIMITED, "paired_public_scope")


def private_sources_allowed(grant):
    return (grant.managed_image and grant.paired_dm and
            (not grant.web_reads or type(grant) is PublicGrant))


class Controls:
    """Control arrives out of band and fences local starts before any cancellation RPC."""
    def __init__(self, grant, *, now=millis, monotonic=time.monotonic, guard=lambda: True):
        self.grant, self.now, self.monotonic, self.guard = grant, now, monotonic, guard
        self.deadline = monotonic()+min(grant.duration_ms, max(0, grant.until_ms-now()))/1000
        self._expired = False
        self.lifecycle = lambda role: True
        self.reason = None
        self.epoch = 1
        self.disabled = set()
        self.scopes = {r: 1 for r in ROLES}

    def left(self):
        # Once either clock has closed the grant, a wall adjustment cannot
        # make an old lease valid again, including during a late receipt.
        remaining = min(self.grant.until_ms-self.now(), int((self.deadline-self.monotonic())*1000))
        if remaining <= 0:
            self._expired = True
        return 0 if self._expired else remaining

    def margin(self, role):
        """Admission only. A healthy accepted request may still use the remaining grant."""
        if self.grant.purpose!="private":
            return 0
        idle=self.grant.choices(self.grant.primary,role)["inactivity_ms"]
        # The archival reserve is already outside the controller's deadline.
        return idle+1000*(self.grant.tool_seconds+2)

    def room(self, role):
        if self.grant.event_dm and role in ("responder", "notes"):
            return False
        return self.left()>self.margin(role)

    def status(self, role=None):
        if self.grant.mode != "active":
            return self.grant.mode
        if self.reason:
            return self.reason
        if not self.left():
            return "expired"
        parent = {"auxiliary":"monolith","recap":"monolith","notes":"responder"}.get(role)
        if role and (role in self.disabled or parent in self.disabled):
            return "role_stopped"
        try:
            if self.guard() is not True or self.lifecycle(role) is not True:
                return "operator_stop"
        except Exception:
            return "control_unavailable"
        return None

    def fence(self, role):
        one(role, ROLES)
        return [self.epoch, self.scopes[role]]

    def scoped_stopped(self, role, fence=None):
        return (role in self.disabled and (fence is None or self.fence(role)==fence)
                and self.status(role)=="role_stopped" and not self.status())

    def check(self, role, fence=None):
        require(not self.status(role) and (fence is None or self.fence(role) == fence), "not_permitted")

    def check_projection(self):
        status=self.status("monolith")
        if status=="role_stopped" and self.scoped_stopped("monolith"):
            raise ScopedProjectionDeclined(self.fence("monolith"))
        require(not status,"not_permitted")

    def stop(self, reason, role=None):
        one(reason, ("pause", "force", "drain", "stop", "expired", "ownership_loss", "revoked"))
        if role:
            self.disabled.add(one(role, ROLES))
            self.scopes[role] += 1
        else:
            self.reason = reason
            self.epoch += 1
