"""Bounded synthetic peer subscriptions. A publication never authorizes an effect."""
from ..codec import key, require
from .journal import change
from .sessions import session_key
from .threads import Threads, impression_stale


def ticket(j, tid):
    return j.get("access","peer-relay."+tid)


def live(j, row):
    d=row.data
    if d["epoch"]!=j.epoch or d["grant"]!=j.grant:
        return False
    w=j.get("workset",d["producer"])
    return bool(w and w.ref==d["source"] and w.data["material"].get("impression") and
                not j.get("followup",d["producer"]) and
                not impression_stale(j,w.data["material"]["impression"]))


class Relay:
    def __init__(self,gate):
        self.g,self.j=gate,gate.j
        self.ident=key("peer-relay-subscriptions",self.j.control.root)

    def subscribe(self, producer, target):
        """Trusted operator wiring, scoped to this synthetic owner grant."""
        j=self.j
        self.g.controls.check("monolith")
        with j._mutex:
            require(producer!=target and self.g.grant.purpose=="synthetic"
                    and len(self.g.grant.backends)==2,"peer_relay_scope")
            threads=Threads(j)
            pairs=[threads.get(tid) for tid in (producer,target)]
            require(all(set(t.domains+w.domains)=={"synthetic"} for t,w in pairs)
                    and not any(j.get("followup",tid) for tid in (producer,target)),"peer_relay_scope")
            row=j.get("cursor",self.ident)
            links=dict(row.data["links"]) if row and row.data["grant"]==j.grant else {}
            require(target not in links and len(links)<8,"peer_relay_subscription")
            links[target]=producer
            return j.emit("workspace.proposed",[change("cursor",self.ident,row,
                          dict(grant=j.grant,links=links))],[p[0].ref for p in pairs],
                          facts=dict(kind="peer_relay_subscription"))

    def advance(self):
        """Invalidate stale offers and activate at most one dormant subscriber."""
        j,g=self.j,self.g
        if not g.cfg.image_recall:
            return None
        with j._mutex:
            row=j.get("cursor",self.ident)
            if not row or row.data["grant"]!=j.grant:
                return None
            threads=Threads(j)
            for target,producer in sorted(row.data["links"].items()):
                t,tw=threads.get(target)
                old=ticket(j,target)
                if (old and old.data["state"]=="offered" and not live(j,old)):
                    # Only a thread made runnable by this exact offer can be put
                    # back to sleep. Preserve independently admitted work.
                    if t.ref==old.ref and t.data["state"]=="runnable":
                        self._transition(t,target,"dormant","peer_relay_stale",old,
                                         dict(old.data,state="stale"),[old.ref])
                        t,tw=threads.get(target)
                        old=ticket(j,target)
                if t.data["state"]!="dormant" or t.data["waiting"] or t.data["eligible_at"]:
                    continue
                if any(j.get(k,target) for k in ("followup","migration")):
                    continue
                if any(a.data["thread"]==target and a.data["state"] not in
                       ("finished","rejected","cancelled","failed") for a in j.items("action").values()):
                    continue
                w=j.get("workset",producer)
                if not w or (old and old.data["source"]==w.ref):
                    continue
                cause=j.detail(w.ref)["facts"]
                ident=cause.get("unit")
                u=j.get("unit",ident) if ident else None
                claim=w.data["material"].get("impression")
                if (not cause.get("workspace_citations") or not claim or not u or
                        u.data["state"]!="completed" or u.data["grant"]!=j.grant or
                        j.get("followup",producer) or impression_stale(j,claim)):
                    continue
                other=next((x for x in g.grant.backends if x!=u.data["provider"]),None)
                bound=j.get("session",session_key(target,"monolith"))
                if not other or (bound and (bound.data["provider"]!=other or
                                             bound.data["status"] not in ("cold","warm"))):
                    continue
                lane=g.ledger.report()["providers"][other]
                if not lane["left"]:
                    continue
                profile=g.grant.backends[other]
                if "monolith" not in profile.roles or not set(w.domains+t.domains+tw.domains)<=set(profile.domains):
                    continue
                d=dict(source=w.ref,producer=producer,backend=other,state="offered",
                       grant=j.grant,epoch=j.epoch)
                self._transition(t,target,"runnable","peer_relay",old,d,[w.ref,u.ref,row.ref])
                return target
        return None

    def _transition(self,t,target,state,reason,old,data,refs):
        self.g.controls.check("monolith")
        return Threads(self.j).transition(target,t.version,state,reason,refs=refs,
                peer_access=(old,data))

    def settle(self,target,service):
        """Seal one offer even on yield; stale and ambiguous work is not replayed."""
        j=self.j
        with j._mutex:
            old=ticket(j,target)
            if not old or old.data["state"]!="offered" or old.data["grant"]!=j.grant:
                return
            state="settled" if live(j,old) else "stale"
            row=j.get("thread",target,required=True)
            frozen=j.get("migration",target)
            # The read has settled, but a prepared transfer owns the exact
            # thread revision. Consume only this offer, preserving that anchor.
            if (row.ref==old.ref and row.data["state"]=="runnable" and
                    not (frozen and frozen.data["state"]=="prepared")):
                self._transition(row,target,"dormant","peer_relay_"+state,old,
                                 dict(old.data,state=state),[old.ref,service])
            else:
                j.emit("workspace.consumed",[change("access","peer-relay."+target,old,
                           dict(old.data,state=state))],
                       [old.ref,service],facts=dict(kind="peer_relay_settlement",used="unassessed"))
