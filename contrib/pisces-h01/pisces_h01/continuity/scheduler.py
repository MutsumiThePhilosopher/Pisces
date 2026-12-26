"""Measured service and dispatch opportunities are distinct clocks. No topic generator."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from .. import meter

from ..codec import flag, name, require
from .journal import integer

@dataclass(frozen=True)
class Scheduling:
    admitted: int = 8
    ready_gap: int = 16
    lease: int = 2
    urgent: int = 4
    retain_focus: bool = True
    background: int = 3
    broadcast: bool = True
    worksets: bool = True
    batch: int = 128
    batch_ms: int = 25
    queue: int = 32
    idle_ms: int = 300_000
    context_bytes: int = 96 * 1024
    workspace_tokens: int = 1200
    broadcast_ms: int = 300_000
    fresh_ms: int = 120_000
    projection_ms: int = 5000
    repeat_limit: int = 2
    exploration: bool = True
    coalition_rank: bool = False
    image_cognition: bool = False
    image_recall: bool = True
    shared_mind: bool = False
    unified_agency: bool = False
    common_projection: bool = False
    measured_routing: bool = False
    h02_dynamics: bool = False
    h02_local_only: bool = False
    listen_when_idle: bool = False
    self_model: bool = False
    self_lab: bool = False
    self_no_feedback: bool = False
    self_no_broadcast: bool = False

    def __post_init__(self):
        integer(self.admitted, 1, 32)
        integer(self.ready_gap, 1, 128)
        integer(self.lease, 1, 32)
        integer(self.urgent, 1, 32)
        integer(self.background, 0, 3)
        integer(self.batch, 1, 128)
        integer(self.batch_ms, 1, 100)
        integer(self.queue, self.admitted+1, 256)
        integer(self.idle_ms, 300_000, 1_800_000)
        integer(self.context_bytes, 1024, meter.INPUT_FRAME)
        integer(self.workspace_tokens, 16, min(meter.TARGET, self.context_bytes))
        integer(self.broadcast_ms, 1, 3_600_000)
        integer(self.fresh_ms, 1, 3_600_000)
        integer(self.projection_ms, 250, 60_000)
        integer(self.repeat_limit, 2, 10)
        for attr in ("retain_focus", "broadcast", "worksets", "exploration", "coalition_rank", "image_cognition", "image_recall", "shared_mind", "unified_agency", "common_projection", "measured_routing", "h02_dynamics", "h02_local_only"):
            flag(getattr(self, attr))
        for attr in ("listen_when_idle", "self_model", "self_lab", "self_no_feedback", "self_no_broadcast"):
            flag(getattr(self, attr))
        require(not self.self_model or self.h02_dynamics and self.broadcast, "self_model_scope")
        require(not (self.self_lab or self.self_no_feedback or self.self_no_broadcast) or self.self_model,
                "self_model_scope")
        require(not self.h02_local_only or self.h02_dynamics,"h02_scope")
        require(not self.unified_agency or self.shared_mind and self.worksets,"unified_scope")
        require(self.image_recall or self.image_cognition,"image_recall_control")
        require(not self.common_projection or self.image_cognition and self.broadcast and (not self.image_recall or self.shared_mind),"common_projection_scope")

    def window(self,target=meter.TARGET):
        require(type(target) is int and target in (*meter.TARGETS,*meter.TERRA_PROFILES),"context_profile")
        return replace(self,context_bytes=meter.INPUT_FRAME,workspace_tokens=target)

    def policy(self):
        """Off-by-default features must not reset an older focus or grant."""
        values = asdict(self)
        for field in ("shared_mind", "unified_agency", "common_projection",
                      "measured_routing", "h02_dynamics", "h02_local_only", "listen_when_idle",
                      "self_model", "self_lab", "self_no_feedback", "self_no_broadcast"):
            if values[field] is False:
                del values[field]
        return values

    @property
    def bound(self):
        return (self.ready_gap+self.admitted)*(self.urgent+1)


@dataclass(frozen=True)
class Ready:
    thread: str
    priority: bool = False
    weight: int = 1
    deferred: bool = False

    def __post_init__(self):
        name(self.thread)
        flag(self.priority)
        integer(self.weight, 1, 4)
        flag(self.deferred)


class Arbiter:
    """One candidate per admitted thread. The oldest *due* ordinary thread wins.

    Late arrivals join the current floor, never earn service during a wait,
    and do not displace a continuously ready contender. One decision consumes
    one opportunity only if commit() is called. No speculative charging.
    """
    def __init__(self, config=Scheduling(), restored=None):
        self.cfg = config
        s = restored or {}
        self.gap = dict(s.get("gap", {}))
        self.active = list(s.get("admitted", []))
        self.cost = dict(s.get("cost", {}))
        self.last = s.get("last")
        self.consecutive = s.get("consecutive", 0)
        self.burst = s.get("burst", 0)
        self.count = s.get("count", 0)
        self.weights = {}

    def decide(self, ready):
        data = {r.thread: r for r in ready}
        require(len(data) == len(ready) <= self.cfg.queue, "scheduler_capacity")
        ordinary = [x.thread for x in ready if not x.priority]
        priority = [x.thread for x in ready if x.priority]
        accepted = [k for k in self.active if k in ordinary]
        accepted += [k for k in ordinary if k not in accepted][:self.cfg.admitted-len(accepted)]
        rejected = [k for k in ordinary if k not in accepted]
        self.weights = {k: v.weight for k, v in data.items()}
        gaps = {k: self.gap.get(k, 0) if k in self.active else 0 for k in accepted}
        due = sorted((k for k in accepted if gaps[k] >= self.cfg.ready_gap),
                     key=lambda k: (-gaps[k], k))
        floor = min((self.cost[k] for k in self.active if k in accepted and k in self.cost),
                    default=0)
        cost = {k: max(floor, self.cost.get(k, floor)) for k in accepted+priority}

        def choose(keys):
            # An interrupted background proposal can resume as ordinary work.
            # If otherwise tied, let another ready thread use this boundary.
            return min(keys, key=lambda k: (cost[k], -gaps.get(k, 0),
                                           data[k].deferred and not data[k].priority, k))

        if priority and (not accepted or self.burst < self.cfg.urgent):
            winner, reason = choose(priority), "interaction"
        elif due:
            winner, reason = due[0], "fairness_due"
        elif accepted:
            if self.cfg.retain_focus and self.last in accepted and self.consecutive < self.cfg.lease:
                winner, reason = self.last, "focus_affinity"
            else:
                other = [k for k in accepted if k != self.last]
                expired = other and self.consecutive >= self.cfg.lease
                winner = choose(other if expired else accepted)
                reason = "lease_expired" if expired else "service"
        else:
            winner, reason = None, "no_ready"
        return dict(winner=winner, reason=reason, position=self.count, admitted=accepted,
                    waiting=rejected, gap=gaps, urgent=priority, cost=cost, weights=self.weights)

    def commit(self, decision):
        d, winner = decision, decision["winner"]
        require(winner and d["position"] == self.count, "arbitration_version")
        urgent = winner in d["urgent"]
        self.count += 1
        self.burst = (self.burst+1 if urgent and d["admitted"] else 0)
        self.consecutive = self.consecutive+1 if winner == self.last else 1
        self.last = winner
        self.active = list(d["admitted"])
        self.cost = dict(d["cost"])
        self.gap = {k: 0 if k == winner else gap+int(not urgent) for k, gap in d["gap"].items()}
        self.weights = d["weights"]
        return self.snapshot()

    def settle(self, tid, occupied_ms):
        require(tid in self.cost, "service_thread")
        self.cost[tid] += max(1, integer(occupied_ms)) * 12//self.weights[tid]

    def yield_focus(self, tid):
        if self.last == tid:
            self.last = None
            self.consecutive = 0

    def snapshot(self):
        return dict(gap=dict(self.gap), admitted=list(self.active), cost=dict(self.cost), last=self.last,
                    consecutive=self.consecutive, burst=self.burst, count=self.count,
                    policy=self.cfg.policy())
