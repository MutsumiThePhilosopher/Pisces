"""Bindings are local, versioned pointers. Provider history has no ownership authority."""
from __future__ import annotations

from ..codec import hashed, key, name, require, uid
from .journal import change, uuid4
from .threads import Threads


def session_key(thread, role):
    # Never reuse a notes/recap or responder transport for a cognitive session.
    return key(thread, role, "scope")


class Sessions:
    def __init__(self, j, controls, providers):
        self.j, self.controls, self.providers = j, controls, providers

    def check(self, backend, role, domains):
        g = self.controls.grant
        self.controls.check(role)
        require(backend in g.backends and backend in self.providers, "backend_disabled")
        b, adapter = g.backends[backend], self.providers[backend]
        b.allows(domains, role)
        require(adapter.profile == b, "model_binding")
        if getattr(adapter, "external", True):
            require(getattr(adapter, "approved", lambda _: False)(g) is True, "provider_unverified")
        return b

    def new(self, thread, role, backend, generation, *, policy):
        g = self.controls.grant
        b = g.backends[backend]
        return dict(schema="pisces.reasoning_session.v1", id=uuid4(), thread=uid(thread),
                    role=role, provider=backend, model=b.model, mode=b.mode, generation=generation,
                    status="cold", policy=policy, epoch=self.j.epoch, synced=0, revision=0,
                    scope=g.policy_version, checkpoint=None, rollover=None,
                    config_hash=hashed(vars(b)))

    def bind(self, inv):
        j, g = self.j, self.controls.grant
        migration = j.get("migration", inv.thread)
        require(not migration or migration.data["state"] != "prepared", "migration_frozen")
        t, w = Threads(j).get(inv.thread)
        k = session_key(inv.thread, inv.role)
        old = j.get("session", k)
        backend = old.data["provider"] if old else g.primary
        b = self.check(backend, inv.role, set(t.domains+w.domains) | set(inv.domains))
        policy = hashed([g.policy_version, g.purpose, vars(b), inv.role,
                         inv.native["system"], self.providers[backend].version])
        if old:
            require(old.data["status"] not in ("invalid", "retired", "reconciling"),
                    "session_unavailable")
            if (old.data["policy"] == policy and old.data["epoch"] == j.epoch
                    and old.data["config_hash"] == hashed(vars(b))):
                return old.data
        new = self.new(inv.thread, inv.role, backend, old.data["generation"]+1 if old else 1,
                       policy=policy)
        if old:
            new["rollover"] = "owner_or_policy_change"
        j.emit("session.opened", [change("session", k, old, new)],
               [t.ref, *([old.ref] if old else [])],
               dict(reason=new["rollover"] or "initial", previous=old.data["id"] if old else None))
        return new

    def current(self, e):
        record = self.j.get("session", session_key(e["thread"], e["role"]))
        return bool(record and record.data["status"] in ("cold", "warm")
                    and record.data["id"] == e["session"] and record.data["epoch"] == e["epoch"]
                    and record.data["generation"] == e["generation"])

    def sync(self, unit, checkpoint=None):
        e = unit.data
        if not self.current(e):
            return
        k = session_key(e["thread"], e["role"])
        old = self.j.get("session", k)
        warm = checkpoint is not None and e["mode"] in ("tools", "codex_session")
        new = dict(old.data, status="warm" if warm else "cold", synced=e["seq"],
                   revision=e["revision"], checkpoint=checkpoint)
        self.j.emit("session.synced", [change("session", k, old, new)], [unit.ref],
                    dict(request=e["request"], mode=e["mode"], warm=warm))

    def invalidate(self, thread, role, reason):
        k = session_key(thread, role)
        old = self.j.get("session", k, required=True)
        changed = dict(old.data, status="invalid", rollover=name(reason), checkpoint=None)
        return self.j.emit("session.invalidated", [change("session", k, old, changed)], [old.ref])
