"""Opt-in H02 owner adapter. One existing journal, no independent timer."""
from dataclasses import asdict, replace
from ..codec import key
from .journal import change, parents
from .dynamics import (SCHEMA, MAX_DT, MAX_NODES, MAX_EDGES, MAX_FEEDBACK, Profile,
                       State, Node, Edge, Observation, Option, advance, assimilate,
                       nominate, sync_nodes, forecast, regulation_cost)
from .grounded_motivation import observation,feedback_ref_current,probe_feedback_deck

class DynamicsOwner:
    def __init__(self,g):
        self.g=g
        self.j=g.j
        self.id=key("h02-dynamics",g.j.control.root)
        self.profile=Profile()
        self.suspended=False
        self.degraded=False
        self.opening = (next(ref for ref in reversed(self.j.order)
                            if self.j.events[ref]["kind"] == "runtime.opened")
                        if g.cfg.self_model else None)

    def read(self):
        row=self.j.get("cursor",self.id)
        if not row:
            return State()
        d=row.data
        if d["schema"]!=SCHEMA or d["profile"]!=asdict(self.profile):
            raise ValueError("dynamics_schema")
        s=dict(d["state"])
        s["nodes"]=tuple(Node(**dict(n,refs=tuple(n["refs"]),
                                  feedback_refs=tuple(n.get("feedback_refs",())),
                                  prediction_refs=tuple(n.get("prediction_refs",())))) for n in s["nodes"])
        return State(**s)

    def graph(self):
        j,g=self.j,self.g
        allowed=g.grant.backends[g.grant.primary].domains
        nodes=[]
        links=[]
        # A newly opened subject can have an empty workset. Its signed work
        # revision is enough for its own resource view, not for a nomination.
        runtime=j.get("runtime",j.grant) if g.grant.research_inbox else None
        subject=runtime.data.get("subject") if runtime else None
        # Bounded current-source graph only, not a history scan.
        def admitted(k,r):
            w=j.get("workset",k)
            material=w.data["material"] if w else {}
            return (r.data["state"] in ("runnable","dormant") and w and
                    set(r.domains+w.domains)<=set(allowed) and not j.get("migration",k) and
                    not j.get("followup",k) and (k==subject or any(material.get(f) for f in
                    ("impression","goal","note","next_action","questions","open","continuations"))))
        ids=sorted((k for (c,k),r in j.records.items() if c=="thread" and admitted(k,r)),
                   key=lambda k:(k!=subject,k))
        for tid in ids[:g.cfg.queue*2]:
            t,w=j.get("thread",tid),j.get("workset",tid)
            if (not t or not w or t.data["state"] not in ("runnable","dormant")
                or j.get("migration",tid) or j.get("followup",tid)
                or not set(t.domains+w.domains)<=set(allowed)):
                continue
            material=w.data["material"]
            im=material.get("impression",{})
            if tid!=subject and not im and not any(material.get(k) for k in
                          ("goal","note","next_action","questions","open","continuations")):
                continue
            roots=tuple(dict.fromkeys((w.ref,*im.get("supports",()),*im.get("challenges",()))))
            if len(roots)>32 or not g.image_cognition.fresh_refs(roots,allowed):
                continue
            nodes.append(Node(tid,roots,base=.6,activation=.6))
            if len(nodes)>=MAX_NODES:
                break
        byroot={n.refs[0]:n.id for n in nodes}
        for n in nodes:
            for ref in n.refs[1:]:
                if ref in byroot and byroot[ref]!=n.id:
                    links.append(Edge(byroot[ref],n.id,1.,(ref,n.refs[0])))
                    if len(links)>=MAX_EDGES:
                        return tuple(nodes),tuple(links)
        return tuple(nodes),tuple(links)

    def feedback(self,s):
        # Only the signed existing GWT verified-check history is imported.
        # UNKNOWN and self-reported success do not generate observations.
        j,g=self.j,self.g
        allowed=g.grant.backends[g.grant.primary].domains
        if g.grant.research_inbox:
            return self.native_feedback(s,allowed)
        row,_,history=g.image_cognition._idle_state()
        if not row or not set(row.domains)<=set(allowed):
            return (),{},None
        bynode={n.id:n for n in s.nodes}
        entries={}
        for h in history.history:
            if h.scope!=j._domain:
                continue
            for a,b,outcome in h.feedback:
                if outcome not in ("useful","unchanged") or not observation(j,a,allowed):
                    continue
                valid=observation(j,b,allowed)
                if not valid or len(valid[0]["threads"])!=1:
                    continue
                tid=valid[0]["threads"][0]
                n=bynode.get(tid)
                seq=j.events[b]["seq"]
                # Before/after must be newer than the current node's source
                # revision; old history may not train a revised source.
                if (not n or seq<=s.watermark or
                    j.events[a]["seq"]<j.events[n.refs[0]]["seq"]):
                    continue
                roots=(a,b)
                if valid[0]["source"]=="synthetic.h02-probe":
                    deck=probe_feedback_deck(j,b,allowed)
                    if not deck: continue
                    roots=(*roots,deck)
                entries[seq]=(Observation(seq,b,node=tid,kind="gain" if outcome=="useful" else "repeat",
                                          gain=1. if outcome=="useful" else 0.),roots)
        rows=sorted(entries.items())[:MAX_FEEDBACK]
        return tuple(x[1][0] for x in rows),{seq:x[1] for seq,x in rows},row.ref

    def native_feedback(self,s,allowed):
        """Only independently comparable signed service pairs can change saturation."""
        from .native_reading import compare
        j=self.j
        entries={}
        for node in s.nodes:
            row=j.get("queue",node.id)
            if not row or not set(row.domains)<=set(allowed):
                continue
            data=row.data
            refs=data.get("observed_services",())
            if len(refs)!=2 or data.get("observation") not in ("unchanged","useful"):
                continue
            a,b=refs
            seq=j.events[b]["seq"]
            if (seq<=s.watermark or j.events[a]["seq"]<j.events[node.refs[0]]["seq"]
                    or j.events[row.ref]["kind"]!="runtime.clock"
                    or j.events[row.ref]["seq"]<=seq):
                continue
            # Recover exact ids from immutable changes, not from incoming text.
            previous=[c["id"] for c in j.detail(a)["changes"] if c["collection"]=="service"]
            if len(previous)!=1:
                continue
            before=j.get("service",previous[0])
            after=j.get("service",data["through"])
            if not (before and after and after.data["thread"]==node.id
                    and before.ref==a and after.ref==b):
                continue
            label,verified=compare(j,before,after,allowed)
            if verified!=(a,b) or label!=data["observation"]:
                continue
            changed=label=="useful"
            entries[seq]=(Observation(seq,b,node=node.id,kind="gain" if changed else "repeat",
                                      gain=float(changed)),(a,b),row.ref)
        rows=sorted(entries.items())[:MAX_FEEDBACK]
        return (tuple(x[0] for _,x in rows),{seq:x[1] for seq,x in rows},
                rows[-1][1][2] if rows else None)

    def permitted(self):
        g=self.g
        from .cognitiond import needs_reconciliation
        if (g.draining or g.controls.status("monolith") or g.j.grant!=g.grant.id
                or not g.active and needs_reconciliation(g.j)):
            return False
        if g.cfg.h02_local_only:
            return not (g.active or g.admitting or g.queue or g.ledger.pending())
        return g.controls.room("monolith") and g.ledger.remaining()>0

    def tick(self,service_activity="idle"):
        g,j=self.g,self.j
        with j._mutex:
            if not self.permitted():
                self.suspended=True
                return None
            old=j.get("cursor",self.id)
            # Expected corrupt/unsupported derived schema may decline this
            # local tick. Journal commit uncertainty is never swallowed.
            try:
                persisted=self.read()
                prior=persisted
                nodes,edges=self.graph()
                allowed=g.grant.backends[g.grant.primary].domains
                bases={n.id:n for n in nodes}
                prior=replace(prior,nodes=tuple(bases[n.id] if
                    n.id in bases and any(not feedback_ref_current(j,r,allowed) for r in n.feedback_refs)
                    else n for n in prior.nodes))
                s=sync_nodes(prior,nodes)
                now=j.monotonic()
                marker=(j.boot,j.epoch,j.grant)
                dt=0.
                if old and tuple(old.data["owner"])==marker and not self.suspended:
                    dt=now-old.data["at"]
                    if not 0<=dt<=MAX_DT:
                        return None
                # A verified result is not knowable before the signed cursor
                # settlement. Apply newly visible events at that boundary;
                # older-epoch history is assimilated only at this read.
                events,roots,receipt=self.feedback(s)
                before=dt
                if events and dt and receipt:
                    e=j.events[receipt]
                    if (e["boot"],e["epoch"],e["grant"])==marker:
                        before=max(0.,min(dt,j.zero+e["elapsed_ms"]/1000-old.data["at"]))
                s=advance(s,before,edges,self.profile)
                for e in events:
                    # Never retain an aggregate after dropping its audit roots.
                    s=replace(s,nodes=tuple(bases[n.id] if n.id==e.node and
                        len(set(n.feedback_refs)|set(roots[e.seq]))>16 else n for n in s.nodes))
                    s=assimilate(s,(e,),self.profile)
                    s=replace(s,nodes=tuple(replace(n,feedback_refs=tuple(dict.fromkeys(
                        (*n.feedback_refs,*roots[e.seq])))[-16:]) if n.id==e.node else n for n in s.nodes))
                s=advance(s,dt-before,edges,self.profile)
                from .dynamics_prediction import read_samples
                s=replace(s,nodes=read_samples(j,s.nodes,self.profile))
                if service_activity not in ("idle","occupied","unknown"): raise ValueError("h02_activity")
                occ=1. if g.active or service_activity=="occupied" else None if (g.admitting or g.queue or service_activity=="unknown") else 0.
                budget_risk=g.ledger.budget_risk()
                from .dynamics_soma import latest_disk
                resource_ref,disk_risk=latest_disk(j, owner=marker if self.opening else None)
                known=[x for x in (budget_risk,disk_risk) if x is not None]
                risk=max(known) if known else None
                s=replace(s,occupancy=occ,risk=risk,budget_risk=budget_risk,disk_risk=disk_risk,
                          resource_ref=resource_ref,load=occ if s.load is None else s.load)
                saved=dict(schema=SCHEMA,profile=asdict(self.profile),owner=list(marker),at=now,state=asdict(s))
                model_refs = []
                if self.opening:
                    from .self_model import assess
                    saved["self_model"], model_refs = assess(g, self.opening, occ)
                # Avoid an append on unchanged immediate checks.
                if (old and tuple(old.data["owner"]) == marker and not self.suspended and not dt
                        and s == persisted and old.data.get("self_model") == saved.get("self_model")):
                    self.degraded=False
                    return s
                refs=list(dict.fromkeys([r for n in s.nodes for r in (*n.refs,*n.feedback_refs,*n.prediction_refs)]
                                        +([resource_ref] if resource_ref else [])+model_refs))
            except (ValueError,KeyError,TypeError,OverflowError):
                self.degraded=True
                return None
            if not self.permitted():
                self.suspended=True
                return None
            j.emit("runtime.clock",[change("cursor",self.id,old,saved)],refs,
                   facts=dict(h02_dynamics=True,elapsed=dt,occupancy=occ,risk=risk,
                              budget_risk=budget_risk,disk_risk=disk_risk,resource_ref=resource_ref,
                              samples=len(events),graph_edges=len(edges),
                              gap=bool(old and (tuple(old.data["owner"])!=marker or self.suspended)),
                              feedback_boundary=receipt if events else None,service_activity=service_activity))
            self.suspended=False
            self.degraded=False
            return s

    def prediction(self,s,outcome):
        """Signed same-thread occupation is an upper bound, not model time.
        No receipt or incomparable measurements => unknown prediction.
        """
        g, j = self.g, self.j
        if g.cfg.h02_local_only or s.load is None:
            return None
        owner = j.boot, j.epoch, j.grant
        fence = g.controls.fence("monolith")
        limit = min(300., g.controls.left() / 1000)
        rows = []
        for unit in g.ledger.current().values():
            d = unit.data
            terminal = j.events[unit.ref]
            if (d.get("thread") != outcome.thread or d.get("state") != "completed"
                    or d.get("accounting") != "known" or d.get("role") != "monolith"
                    or type(d.get("presented")) is not int or d.get("fence") != fence
                    or terminal["kind"] != "compute.terminal"
                    or (terminal["boot"], terminal["epoch"], terminal["grant"]) != owner):
                continue
            sources = parents(terminal, j.detail(unit.ref))
            if len(sources) != 1:
                continue
            start_ref, = sources
            start = j.events[start_ref]
            if (start["kind"] != "input.presented"
                    or (start["boot"], start["epoch"], start["grant"]) != owner
                    or j.detail(start_ref)["facts"].get("request") != d["request"]):
                continue
            duration = (terminal["elapsed_ms"] - start["elapsed_ms"]) / 1000
            if 0 < duration <= limit:
                rows.append((terminal["seq"], duration, unit.ref))
        if not rows: return None
        rows=sorted(sorted(rows)[-8:],key=lambda x:x[1])
        sample=rows[len(rows)//2]
        rest=forecast(s,sample[1],0.,profile=self.profile)
        work=forecast(s,sample[1],1.,profile=self.profile)
        d=regulation_cost(rest,self.profile)-regulation_cost(work,self.profile)
        return dict(horizon_s=sample[1],rest_load=rest.load,work_load=work.load,
                    delta=d,source=sample[2],coverage="observed_wall_upper_bound")

    def score(self,outcome):
        estimate=self.estimate(outcome)
        return estimate["value"] if estimate else None

    def estimate(self,outcome):
        # Read-only nomination. Existing board is the sole selector.
        if self.degraded: return None
        try:
            j = self.j
            with j._mutex:
                s = self.read()
                state = j.get("cursor", self.id)
                budget_risk = self.g.ledger.budget_risk()
                budget = j.get("grant", self.g.grant.id)
            n=next((n for n in s.nodes if n.id==outcome.thread),None)
            if not n or any(not feedback_ref_current(self.j,r,self.g.grant.backends[self.g.grant.primary].domains) for r in n.feedback_refs) or not self.g.image_cognition.fresh_refs(n.refs,self.g.grant.backends[self.g.grant.primary].domains):
                return None
            if n.prediction_refs:
                from .dynamics_prediction import current
                if not current(self.j,n.prediction_refs): return None
            # Disk freshness is soft evidence only. Never use legacy cap
            # or a stale sample as a current resource estimate.
            if s.disk_risk is not None:
                from .dynamics_soma import latest_disk
                resource_ref,_=latest_disk(j, owner=(j.boot, j.epoch, j.grant) if self.opening else None)
                if resource_ref!=s.resource_ref:
                    s=replace(s,disk_risk=None,risk=s.budget_risk)
            budget_ref = None
            if budget_risk != s.budget_risk:
                # The current signed booking total explains a live ranking
                # rebase without rewriting the prior H02 cursor.
                if (budget and set(budget.domains) == {j._domain}
                        and budget.data["epoch"] == j.epoch):
                    budget_ref = budget.ref
                else:
                    budget_risk = None
                risk = max((x for x in (s.disk_risk, budget_risk) if x is not None), default=None)
                s = replace(s, budget_risk=budget_risk, risk=risk)
            prediction=self.prediction(s,outcome)
            ig=None
            cost=None
            if outcome.kind=="probe":
                # Binary information gain has at most one bit, and this is
                # an explicit signed estimate, not a reward or an action.
                ig=min(1.,outcome.information_gain)
                cost=min(1.,outcome.cost/self.g.grant.calls)
            opts=nominate(s,(Option(outcome.id,outcome.thread,tuple(outcome.refs),kind=outcome.kind,
                                      cost=cost,information_value=ig,
                                      regulation_delta=prediction["delta"] if prediction else None),),self.profile)
            return dict(value=.55+.40*opts[0].value,features=dict(opts[0].features),
                        forecast=prediction,state_ref=state.ref,
                        **({"budget_ref":budget_ref} if budget_ref else {})) if opts else None
        except (ValueError,KeyError,TypeError,OverflowError):
            return None
