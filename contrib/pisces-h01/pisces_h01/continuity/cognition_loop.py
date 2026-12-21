"""Event-driven local cognition over H01's authoritative journal.

Local codelets produce data and never obtain a tool credential, publish a
message or open a request. The gateway remains the sole compute owner.
"""
from dataclasses import asdict
from heapq import nlargest

from ..codec import Rejected, hashed, key, require
from . import cognition_memory as memory
from . import cognition_motivation as motivation
from .cognition_attention import Codelet, DEBT_CAP, fanout, select
from .journal import change, safe
from .threads import Threads, impression_stale

LANES = (
    Codelet("sensor", frozenset(("observation","body"))),
    Codelet("memory", frozenset(("recall",))),
    Codelet("world", frozenset(("belief","forecast","contradiction","prediction_error","prediction_confirmation","coverage_gap","impression"))),
    Codelet("reflection", frozenset(("explore","reflect","continuation"))),
)
WORLD_KINDS = LANES[2].kinds
SCOPED_LIMIT = 32


class CognitiveLoop:
    def __init__(self, gate):
        self.g, self.j = gate, gate.j
        self.memory_encoder = None

    def _memory(self, authorized, query):
        j = self.j
        rows = nlargest(96,j.items("workset").values(),key=lambda w:j.events[w.ref]["seq"])
        candidates = []
        domains = {}
        versions = {}
        for w in rows:
            if not set(w.domains)<=authorized:
                continue
            event = j.events[w.ref]
            thread = j.detail(w.ref)["facts"]["thread"]
            if j.get("followup",thread):
                continue
            data = w.data["material"]
            versions[w.ref]=thread
            claim=data.get("impression")
            for field in ("note","page","draft","position"):
                if field in data:
                    candidates.append(dict(ref=w.ref, kind="workset", text=data[field],
                                           when=event["ingested"], status="active",
                                           bridge=(dict(ref=w.ref,kind="impression") if claim else None)))
                    domains[(w.ref,"workset")] = set(w.domains)
                    break
            if claim:
                trust = tuple(dict(ref=ref,kind="workset",relation=kind)
                              for kind in ("supports","challenges") for ref in claim[kind])
                candidates.append(dict(ref=w.ref,kind="impression",text=claim["cue"]+" "+claim["statement"],
                                       links=list(trust),status=("superseded" if impression_stale(j,claim)
                                                                 else claim["assessment"]),
                                       when=event["ingested"]))
                domains[(w.ref,"impression")] = set(w.domains)
        from .threads import image_recall_current
        def current(ref,kind):
            if ((ref,kind) not in domains or not domains[(ref,kind)]<=authorized
                    or not image_recall_current(j,ref,versions[ref],authorized)):
                return False
            if kind=="impression":
                record=j.get("workset",versions[ref])
                claim=record.data["material"].get("impression")
                return bool(claim and not impression_stale(j,claim))
            return True
        return memory.propose(candidates, query, authorize=current,
                              encoder=self.memory_encoder,now=j.clock(),limit=3,hops=2)

    def frame(self, inv, profile, *, slots=3, byte_cap=3200):
        j = self.j
        t,w = Threads(j).get(inv.thread)
        scope=set(t.domains+w.domains)|set(inv.domains)|{j._domain}
        for ref in inv.sources:
            if ref in j.events:
                scope.update(j.events[ref]["domains"])
        require(scope<=set(profile.domains),"cognition_scope")
        allowed=set(scope)
        scope=tuple(sorted(scope))
        if not scope:
            return None
        space=key("cognition-image", inv.thread, inv.role, ",".join(scope))
        previous=j.get("cursor",space)
        prior=previous.data if previous else {}
        idle_row, idle_info, state=self._idle_state()
        candidates, authorized, revisions = [], set(), {}
        nominated=set()
        origins={}
        def add(kind, refs, body, priority, question=None, dependency=None):
            refs=tuple(dict.fromkeys(refs))
            scope_of=set()
            for ref in refs:
                row=j.events.get(ref)
                if not row or not set(row["domains"])<=allowed:
                    return
                scope_of.update(row["domains"])
            try:
                safe(body)
            except Rejected:
                return
            ident=key("image-card",kind,hashed(list(refs)),hashed(body))
            # Batch members can share the same signed event and identical
            # excerpts. Present the claim once rather than fail admission or
            # award one vote per receipt alias.
            if ident in nominated:
                return
            nominated.add(ident)
            candidates.append(dict(id=ident,kind=kind,refs=list(refs),scope=sorted(scope_of),
                                   priority=priority,question=question,body=body))
            authorized.update(refs)
            if dependency:
                revisions[ident]=dependency
            return ident
        query=" ".join(x for x in (t.data["topic"],t.data["goal"],w.data["material"].get("note")) if x)
        for _, r in list(self.g.inbox.relevant(inv.thread,interaction=inv.role=="responder"))[-4:]:
            o=r.data["observation"]
            if o["phase"] not in ("deleted","gap"):
                add("observation",[r.ref],dict(content=o["content"][:360],
                                              revision=o["revision"],phase=o["phase"]),.95)
                if not query:
                    query=o["content"]
        add("body",[w.ref],dict(permits=max(0,self.g.ledger.remaining()),
                               deadline_ms=max(0,self.g.controls.left()),
                               pending=bool(self.g.ledger.pending())),.1)

        if self.g.compiler.workspace:
            # A wide request may rebuild from cold after compilation. Keep
            # still-elected world rows eligible for the same image election;
            # a presentation receipt cannot prove the old prefix survived.
            for native_id, r in self.g.compiler.workspace.visible(
                    inv.thread,profile,role=inv.role,current=bool(profile.target)):
                d=r.data["content"]
                if d["kind"] in WORLD_KINDS:
                    body=dict(d["data"],source_refs=d["refs"])
                    cid=add(d["kind"],[r.ref],body,.72,dependency=r.data["dependencies"])
                    if cid:
                        origins[cid]=dict(id=native_id,ref=r.ref,hash=hashed(body))

        from .peer_relay import live, ticket
        peer=ticket(j,inv.thread) if inv.role=="monolith" and self.g.cfg.image_recall else None
        relay_ref=None
        if peer and peer.data["state"]=="offered" and live(j,peer):
            src=j.get("workset",peer.data["producer"],required=True)
            claim=src.data["material"]["impression"]
            dep="impression."+peer.data["producer"]
            add("impression",[src.ref],dict(cue=claim["cue"],statement=claim["statement"],
                assessment=claim["assessment"],peer=True),.82,dependency={dep:self.g.inbox.deps.version(dep)})
            relay_ref=src.ref
        hits=self._memory(allowed,query[:512]) if self.g.cfg.image_recall and query.strip() else ()
        for hit in hits:
            refs=[hit["seed"]["ref"],*(v["ref"] for v in hit["linked"])]
            deps={}
            for ref in refs:
                past=j.detail(ref)["facts"]["thread"]
                dep="impression."+past
                deps[dep]=self.g.inbox.deps.version(dep)
            # A consolidated answer with its evidence ranks above presenting
            # the same source notes as separate new recalls.
            strength=.68 if hit["seed"]["kind"]=="impression" else .64
            add("recall",refs,hit,strength,dependency=deps)
            if len(set(refs))>1:
                scope_text=",".join(scope)
                opt=motivation.Wander(key("reflection",*refs),scope_text,inv.thread,1.0,tuple(refs))
                decision=motivation.propose(motivation.Resources(scope_text,j.clock()//1000,
                    self.g.ledger.remaining(),1,frozenset(authorized),
                    idle=not any(c["kind"]=="observation" for c in candidates)),state,wanders=(opt,))
                if decision.kind!="noop":
                    add("reflect",decision.refs,asdict(decision),.49,dependency=deps)

        active=idle_info.get("active")
        background_card=None
        activation=idle_info.get("activation",{})
        if (active and active["thread"]==inv.thread and inv.role=="monolith" and
                activation.get("epoch")==j.epoch and activation.get("grant")==j.grant and
                self.fresh_activation(activation) and self.fresh_plan(idle_row,active,activation,allowed)):
            description=dict(active)
            if active["kind"]=="probe":
                deck=j.get("cursor",key("image-probe-deck",j.control.root))
                if deck and set(deck.domains)<=allowed:
                    planned=next((x for x in deck.data["probes"] if x["id"]==active["id"]
                                  and x["thread"]==inv.thread),None)
                    if planned:
                        alternatives=[]
                        for h in deck.data["hypotheses"]:
                            excerpts=[]
                            for ref in h["refs"]:
                                ev=j.events.get(ref)
                                if (not ev or ref not in active["refs"] or
                                        not set(ev["domains"])<=allowed or
                                        ev["kind"] not in ("thread.created","workset.committed")):
                                    continue
                                for ch in j.detail(ref)["changes"]:
                                    if ch["collection"]=="workset" and not j.get("followup",ch["id"]):
                                        note=ch["data"]["material"].get("note")
                                        if note:
                                            excerpts.append(dict(ref=ref,text=note[:300]))
                            alternatives.append(dict(id=h["id"],prior=h["weight"],sources=excerpts[:2]))
                        description.update(rivals=alternatives,estimated_positive=planned["likelihoods"],
                                           estimated_only=True)
                        background_card=add("explore",active["refs"],description,.84)
            else:
                background_card=add("reflect",active["refs"],description,.84)
        if inv.role=="monolith" and prior.get("segment") and prior["segment"]!=inv.segment:
            continuation=w.data["material"].get("continuations",[])
            if continuation:
                add("continuation",[w.ref],dict(last=continuation[-1],version=w.version),.8)
        fair=key("image-fair",space)
        acknowledged=j.get("cursor",fair)
        debt=acknowledged.data["debt"] if acknowledged else {}
        pools=[iter(codelet.propose(candidates,authorized)) for codelet in LANES]
        projected=[]
        # Round-robin nominations so an early producer cannot fill the staging
        # array before a later producer gets to compete.
        while pools and len(projected)<SCOPED_LIMIT:
            remaining=[]
            for pool in pools:
                nominee=next(pool,None)
                if nominee is not None:
                    projected.append(nominee)
                    remaining.append(pool)
                    if len(projected)==SCOPED_LIMIT:
                        break
            pools=remaining
        election=select({},projected,trusted_refs=authorized,slots=slots,
                        bytes_budget=byte_cap,lane_age=debt,native=origins)
        groups=fanout(election,{inv.role:allowed})[inv.role]
        cards=[card for group in groups for card in group["cards"]]
        refs=sorted({ref for card in cards for ref in card["refs"]})
        deps={k:v for c in cards for k,v in revisions.get(c["id"],{}).items()}

        state=dict(segment=inv.segment, selected=[v["id"] for v in cards],
                   history=prior.get("history",[]),deferred=prior.get("deferred",[]),
                   thread_version=w.version, role=inv.role)
        # Only source references, decision IDs and cursors are journaled here;
        # the workset and observation journals are canonical for content.
        if state!=prior:
            event=j.emit("workspace.selected",[change("cursor",space,previous,state)],
                         refs or [w.ref],facts=dict(cognition_image=True,decision=election["decisions"],
                                                    thread=inv.thread),domains=scope)
        else:
            event=previous.ref
        recalls, recall_sources, recall_claims = {}, {}, {}
        for card in cards:
            if card["kind"] != "recall":
                continue
            body = card["body"]
            bridges = {path["via_claim"] for path in body.get("paths",()) if "via_claim" in path}
            for item in (body["seed"], *body["linked"]):
                ref=item["ref"]
                if ref not in card["refs"]:
                    continue
                tid=j.detail(ref)["facts"]["thread"]
                recall_sources[ref]=tid
                if item["kind"]=="impression" or ref in bridges:
                    recall_claims[ref]=tid
                if inv.role=="monolith" and not item["truncated"] and item["kind"]=="workset":
                    recalls[ref]=tid
        return dict(cards=cards,refs=refs,dependencies=deps,event=event,space=space,
                    native_cards=[origins[c["id"]] for c in cards if c["id"] in origins],
                    fair=dict(id=fair,eligible=election["eligible"],served=election["served"]),
                    background=(dict(ref=idle_row.ref,sources=active["refs"]) if background_card
                                and any(c["id"]==background_card for c in cards) else None),
                    recalls=recalls,recall_sources=recall_sources,recall_claims=recall_claims,peer_relay=relay_ref if any(
                        c["kind"]=="impression" and c["body"].get("peer") and relay_ref in c["refs"]
                        for c in cards) else None)

    def _idle_state(self):
        row=self.j.get("cursor",key("image-dmn",self.j.control.root))
        value=row.data if row else {}
        state=motivation.MotivationState(
            tuple(motivation.History(**h) for h in value.get("history",[])),
            tuple(motivation.Deferred(scope=d["scope"],thread=d["thread"],
                                      refs=tuple(d["refs"]),cost=d["cost"])
                  for d in value.get("deferred",[])))
        return row,value,state

    def _history_rows(self,rows):
        result=[asdict(x) for x in rows]
        if not self.g.reflections:
            for x in result:
                x.pop("feedback",None)
                x.pop("tried_pair",None)
        return result

    def fresh_activation(self, marker):
        started=marker.get("at")
        now=self.j.clock()
        return type(started) is int and 0<=now-started<=self.g.cfg.fresh_ms

    def fresh_refs(self, refs, allowed):
        """Check current source versions before presenting or resuming a plan."""
        j=self.j
        for ref in refs:
            event=j.events.get(ref)
            if not event or not set(event["domains"])<=set(allowed):
                return False
            if self.g.reflections and event["kind"]=="inbox.ingested":
                from .grounded_motivation import observation
                if not observation(j,ref,allowed):
                    return False
            if event["kind"] in ("workset.committed","thread.created"):
                tid=j.detail(ref)["facts"]["thread"]
                row=j.get("workset",tid)
                if not row or row.ref!=ref or j.get("followup",tid):
                    return False
                claim=row.data["material"].get("impression")
                if claim and impression_stale(j,claim):
                    return False
        return True

    def fresh_plan(self,row,active,marker,allowed):
        if (marker.get("recorded_intention") and self.g.controls.status("monolith") or
                not self.fresh_refs(active["refs"],allowed)):
            return False
        from .grounded_intention import active_current
        tid=active["thread"]
        if self.g.reflections and active["reason"]=="explore_grounded_relation":
            from .grounded_motivation import relation
            t,w=self.j.get("thread",tid),self.j.get("workset",tid)
            if not t or not w or relation(self.j,t,w,allowed)!=(active["id"],tuple(active["refs"])):
                return False
        return active_current(self.j,row,marker,active,self.j.get("thread",tid),
                              self.j.get("workset",tid),allowed)

    def recover_idle(self):
        """Close an abandoned activation. Never replay an attempted compute/effect."""
        j=self.j
        with j._mutex:
            row,old,state=self._idle_state()
            active=old.get("active")
            marker=old.get("activation",{})
            if (not active or marker.get("epoch")==j.epoch and
                    marker.get("grant")==j.grant):
                return None
            self.g.controls.check("monolith")
            tid=active["thread"]
            t,w=Threads(j).get(tid)
            prior=marker.get("through")
            seen=[]
            possible=False
            for collection in ("unit","action","service"):
                for entry in j.items(collection).values():
                    if (entry.data.get("thread")==tid and
                            (prior is None or j.events[entry.ref]["seq"]>prior)):
                        seen.append(entry.ref)
                        if collection=="unit" and entry.data["state"] in ("reserved","running","cancelling","unknown"):
                            possible=True
                        if collection=="action" and entry.data["state"] not in ("finished","cancelled","failed","rejected"):
                            possible=True
            if possible or self.g.ledger.pending():
                return "unreconciled"
            allowed=self.g.grant.backends[self.g.grant.primary].domains
            fresh=self.fresh_plan(row,active,marker,allowed)
            owns=t.ref==row.ref and t.data["state"]=="runnable" and not t.data["waiting"]
            resume=bool(prior is not None and not seen and owns and fresh and
                        self.fresh_activation(marker) and
                        w.ref==marker.get("workset") and not j.get("migration",tid))
            defer=tuple(d for d in state.deferred if d.thread!=tid)
            state=motivation.MotivationState(state.history,defer)
            proposal=motivation.Proposal(**dict(active,refs=tuple(active["refs"])))
            new=(motivation.settle_verified(state,proposal,j.clock()//1000,
                                  "interrupted" if resume else "unknown") if self.g.reflections else
                 motivation.settle(state,proposal,j.clock()//1000,
                                  "interrupted" if resume else "unchanged"))
            label="recovered" if resume else "discarded"
            saved=dict(history=self._history_rows(new.history[-32:]),
                       deferred=[asdict(h) for h in new.deferred[-16:]],active=None,
                       recovery=label)
            refs=[row.ref,*seen[-8:]]
            if owns and not list(self.g.inbox.relevant(tid)):
                Threads(j).transition(tid,t.version,"dormant","background_"+label,
                                      refs=refs,image_cursor=(row,saved))
            else:
                j.emit("workspace.consumed",[change("cursor",key("image-dmn",j.control.root),row,saved)],
                       refs,facts=dict(cognition_image=True,source="background",outcome=label))
            return label

    def idle_candidates(self):
        """Read-only grounded producer proposal, before any runnable transition."""
        j=self.j
        if self.g.draining or self.g.active or self.g.ledger.pending():
            return ()
        if self.g.reflections and (self.g.admitting or self.g.queue or
                self.g.controls.status("monolith") or not self.g.controls.room("monolith")):
            return ()
        current, old, state=self._idle_state()
        if old.get("active"):
            return ()  # An unresolved prior activity is not consent to repeat it.
        allowed=set(self.g.grant.backends[self.g.grant.primary].domains)
        wanders=[]
        viewers=set()
        selected, hypothesis, probes = {}, (), ()
        from .grounded_intention import eligible as intention_eligible, source as intention_source, possible as intention_possible
        checked_intentions=0
        if self.g.reflections:
            from .sessions import session_key
            providers=self.g.ledger.report()["providers"]
            blocked={x.data["thread"] for x in j.items("action").values()
                     if x.data["state"] not in ("finished","rejected","cancelled","failed")}
        for tid,t in sorted(j.items("thread").items()):
            w=j.get("workset",tid)
            if (not w or t.data["state"]!="dormant" or t.data["waiting"] or
                    j.get("followup",tid) or j.get("migration",tid) or
                    not set(w.domains+t.domains)<=allowed):
                continue
            if self.g.reflections:
                pinned=j.get("session",session_key(tid,"monolith"))
                if (tid in blocked or t.data.get("eligible_at") and j.clock()<t.data["eligible_at"]
                        or pinned and providers.get(pinned.data["provider"],{}).get("left",0)<=0):
                    continue
            im=w.data["material"].get("impression",{})
            refs=tuple(dict.fromkeys([w.ref,*im.get("supports",[]),*im.get("challenges",[])]))
            if len(refs)>=2 and self.fresh_refs(refs,allowed):
                wander=motivation.Wander(key("image-idle-wander",tid),j._domain,tid,1,refs)
                if self.g.reflections:
                    from .grounded_motivation import relation
                    if pair:=relation(j,t,w,allowed):
                        ident,roots=pair
                        if any(h.scope==j._domain and h.id==ident and h.tried_pair for h in state.history):
                            continue
                        wander=motivation.Wander(ident,j._domain,tid,1,roots,
                                                reason="explore_grounded_relation")
                        refs=roots
            elif (self.g.reflections and not self.g.controls.status("monolith")
                    and self.g.controls.room("monolith") and not self.g.admitting and not self.g.queue):
                if checked_intentions>=SCOPED_LIMIT or not intention_possible(j,current,state,t,w):
                    continue
                checked_intentions+=1
                refs=intention_source(j,t,w,allowed)
                if not refs or not self.fresh_refs(refs,allowed) or not intention_eligible(j,current,state,t,w,refs,allowed):
                    continue
                wander=motivation.Wander(key("image-idle-intention",tid),j._domain,tid,1,refs,
                                         reason="revisit_recorded_continuation")
            else:
                continue
            viewers.update(refs)
            wanders.append(wander)
            selected[tid]=t
            if len(wanders)>=SCOPED_LIMIT:
                break
        deck=j.get("cursor",key("image-probe-deck",j.control.root))
        if deck and set(deck.domains)<=allowed:
            refs=deck.data["refs"]
            if self.fresh_refs(refs,allowed):
                viewers.update(refs)
                hypothesis=tuple(motivation.Hypothesis(h["id"],h["weight"],tuple(h["refs"]))
                                 for h in deck.data["hypotheses"])
                probes=tuple(motivation.Probe(x["id"],j._domain,x["thread"],
                             tuple(tuple(v) for v in x["likelihoods"]),x["cost"],tuple(x["refs"]))
                             for x in deck.data["probes"] if x["thread"] in selected)
        state=motivation.MotivationState(state.history,tuple(d for d in state.deferred
                  if d.thread in selected and set(d.refs)<=viewers))
        resources=motivation.Resources(j._domain,j.clock()//1000,
                    self.g.ledger.remaining(),1,frozenset(viewers))
        if not self.g.reflections:
            proposals=(motivation.propose(resources,state,hypothesis,probes,tuple(wanders)),)
        else:
            proposals=motivation.nominate(resources,state,hypothesis,probes,tuple(wanders))
            from .reflection_board import valid_feedback
            proposals=sorted(proposals,key=lambda p:(p.kind!="resume",
                       -motivation.interest(state,p,valid=lambda r:valid_feedback(self.g,r,allowed)),p.thread,p.id))
        result=[]
        admitted=set()
        for outcome in proposals:
            if outcome.kind=="noop":
                continue
            if self.g.reflections and (outcome.kind not in ("wander","resume") or outcome.thread in admitted):
                continue
            admitted.add(outcome.thread)
            result.append((current,state,selected[outcome.thread],outcome))
            if len(result)>=4:
                break
        return tuple(result)

    def idle_candidate(self):
        candidates=self.idle_candidates()
        return candidates[0] if candidates else None

    def idle(self):
        j=self.j
        self.g.controls.check("monolith")
        with j._mutex:
            return self._activate_idle()

    def _activate_idle(self):
        j=self.j
        candidates=self.idle_candidates()
        if not candidates:
            return None
        candidate=candidates[0]
        if self.g.reflections:
            from .reflection_board import selected_reflection
            board=self.g.compiler.workspace
            selected=j.get("cursor","board")
            if not selected:
                return None
            order={ident:n for n,ident in enumerate(selected.data["selected"])}
            eligible=[c for c in candidates if selected_reflection(board,c[-1])]
            if not eligible:
                return None
            candidate=min(eligible,key=lambda c:order[key("common-native","common_reflection",c[-1].thread)])
        current,state,t,outcome=candidate
        saved=dict(history=self._history_rows(state.history),deferred=[asdict(x) for x in state.deferred],
                   active=asdict(outcome),activation=dict(epoch=j.epoch,grant=j.grant,
                            through=len(j.order)+1,at=j.clock(),workset=j.get("workset",outcome.thread,required=True).ref))
        from .grounded_intention import eligible as intention_eligible, source as intention_source, possible as intention_possible
        w=j.get("workset",outcome.thread,required=True)
        allowed=set(self.g.grant.backends[self.g.grant.primary].domains)
        proof=intention_source(j,t,w,allowed) if self.g.reflections and intention_possible(j,current,state,t,w) else None
        if proof and tuple(outcome.refs)==proof and intention_eligible(j,current,state,t,w,proof,allowed):
            saved["activation"]["recorded_intention"]=list(proof)
        refs=list(outcome.refs)
        if self.g.native_reflections:
            from .native_reading import previous
            before=previous(j,outcome.thread)
            if (before and before.data.get("segment") and set(before.domains)<=allowed
                    and before.data.get("thread")==outcome.thread):
                saved["activation"]["before_service"]=before.data["segment"]
                refs.append(before.ref)
        Threads(j).transition(outcome.thread,t.version,"runnable",outcome.reason,
                              refs=refs,image_cursor=(current,saved))
        return outcome.thread

    def register_probes(self, hypotheses, probes):
        """Trusted test/operator input; values are hypotheses, never actions."""
        j=self.j
        self.g.controls.check("monolith")
        require(len(hypotheses)<=8 and len(probes)<=8,"image_probe_size")
        hs=[asdict(h) for h in hypotheses]
        ps=[asdict(p) for p in probes]
        refs=sorted({x for row in (*hs,*ps) for x in row["refs"]})
        allowed=set(self.g.grant.backends[self.g.grant.primary].domains)
        require(bool(refs) and all(x in j.events and set(j.events[x]["domains"])<=allowed for x in refs)
                and all(p["scope"]==j._domain and j.get("workset",p["thread"]) for p in ps),
                "image_probe_scope")
        k=key("image-probe-deck",j.control.root)
        return j.emit("workspace.proposed",[change("cursor",k,j.get("cursor",k),
                    dict(hypotheses=hs,probes=ps,refs=refs))],refs,
                    facts=dict(cognition_image=True,source="operator",kind="hypotheses"))

    def settle_idle(self, thread, service, *, interrupted, modified, completed, check_refs=()):
        j=self.j
        row,old,state=self._idle_state()
        signed=next((s for s in j.items("service").values() if s.ref==service),None)
        if (not signed or signed.data["thread"]!=thread or
                signed.data["owner"]!=j.epoch or signed.data["state"]=="active"):
            return
        v=old.get("active")
        if not v:
            deferred=next((d for d in state.deferred if d.thread==thread),None)
            if not completed or deferred is None:
                return
            proposal=motivation.Proposal("resume",deferred.scope,thread,
                                         refs=deferred.refs,cost=deferred.cost)
        else:
            activation=old.get("activation",{})
            if (v["thread"]!=thread or activation.get("epoch")!=j.epoch or
                    activation.get("grant")!=j.grant or j.events[service]["seq"]<=activation["through"]):
                return
            proposal=motivation.Proposal(**dict(v,refs=tuple(v["refs"])))
        allowed=self.g.grant.backends[self.g.grant.primary].domains
        if interrupted and (not self.fresh_refs(proposal.refs,allowed) or
                            v and (not self.fresh_activation(old.get("activation",{})) or
                                   not self.fresh_plan(row,v,old.get("activation",{}),allowed))):
            interrupted=False
            state=motivation.MotivationState(state.history,tuple(d for d in state.deferred if d.thread!=thread))
        # A changed workset is not evidence that its content improved.
        label=("interrupted" if interrupted else
               "resumed" if proposal.kind=="resume" and completed else "unchanged")
        feedback=()
        if self.g.reflections:
            from .grounded_motivation import covered_feedback
            if label=="unchanged":
                if self.g.native_reflections:
                    from .native_reading import verified_pair
                    label,feedback=verified_pair(self.g,row,v,old.get("activation",{}),signed,allowed) if v and completed else ("unknown",())
                else:
                    label,feedback=(covered_feedback(j,row,v,old.get("activation",{}),service,check_refs,allowed)
                                    if v and completed else ("unknown",()))
            new=motivation.settle_verified(state,proposal,j.clock()//1000,label,feedback,completed=completed)
        else:
            new=motivation.settle(state,proposal,j.clock()//1000,label)
        if (v and proposal.kind=="resume" and completed and not interrupted and
                old.get("activation",{}).get("recorded_intention")):
            original=motivation.Proposal("wander",proposal.scope,thread,
                        id=key("image-idle-intention",thread),refs=proposal.refs,cost=proposal.cost,
                        reason="revisit_recorded_continuation")
            new=(motivation.settle_verified(new,original,j.clock()//1000,"unknown")
                 if self.g.reflections else motivation.settle(new,original,j.clock()//1000,"unchanged"))
        if self.g.reflections and proposal.kind=="resume" and completed and not interrupted:
            from .grounded_motivation import relation
            t,w=j.get("thread",thread),j.get("workset",thread)
            pair=relation(j,t,w,allowed) if t and w else None
            if pair and pair[1]==proposal.refs:
                original=motivation.Proposal("wander",proposal.scope,thread,pair[0],pair[1],
                                             reason="explore_grounded_relation")
                new=motivation.settle_verified(new,original,j.clock()//1000,"unknown",completed=True)
        saved=dict(history=self._history_rows(new.history[-32:]),
                   deferred=[asdict(x) for x in new.deferred[-16:]],active=None)
        refs=[service,*proposal.refs,*feedback]
        t=j.get("thread",thread,required=True)
        pending=any(a.data["thread"]==thread and a.data["state"] not in
                    ("finished","rejected","cancelled","failed") for a in j.items("action").values())
        if (interrupted and not pending and t.data["state"]=="runnable" and not t.data["waiting"]
                and not list(self.g.inbox.relevant(thread))):
            Threads(j).transition(thread,t.version,"dormant","background_interrupted",
                                  refs=refs,image_cursor=(row,saved))
            return
        j.emit("workspace.consumed",[change("cursor",key("image-dmn",j.control.root),row,saved)],refs,
                 facts=dict(cognition_image=True,source="background",outcome=label,
                            semantic_quality="unassessed",workset_changed=modified,
                            **({"feedback_kind":("verified_observation_change" if label=="useful" else
                                  "verified_observation_equal" if feedback else label)}
                               if self.g.reflections else {})))

    def _retire_presented_continuation(self,e,part):
        """Only the exact signed selected frame can retire its deferred proposal."""
        j=self.j
        frame=part["refs"][-1]
        event=j.events.get(frame)
        if not event or event["kind"]!="workspace.selected":
            return None
        fact=j.detail(frame)
        if not fact["facts"].get("cognition_image") or fact["facts"]["thread"]!=e["thread"]:
            return None
        space=key("cognition-image",e["thread"],e["role"],",".join(event["domains"]))
        for item in fact["changes"]:
            if item["collection"]!="cursor" or item["id"]!=space:
                continue
            current=j.get("cursor",space)
            if not current or current.ref!=frame or current.data!=item["data"]:
                return None
            state=current.data
            if state["segment"]!=e["segment"] or state["role"]!=e["role"]:
                return None
            work=j.get("workset",e["thread"])
            pending=state["deferred"]
            remaining=[x for x in pending if not (
                isinstance(x,dict) and x.get("kind")=="continuation" and
                x.get("id") in state["selected"] and work and x.get("ref")==work.ref
                and work.ref in part["refs"])]
            if remaining!=pending:
                return change("cursor",space,current,dict(state,deferred=remaining))
        return None

    def receipt(self, packet, outcome):
        e,j=packet.envelope,self.j
        with j._mutex:
            unit=j.get("unit",e["request"])
            if not unit or not unit.data.get("presented"):
                return
            part=next((row for row in packet.manifest["included"]
                       if row["kind"]=="image_workspace"),None)
            tracker=key("image-compute-receipt",e["request"])
            if not part or j.get("cursor",tracker):
                return
            updates=[change("cursor",tracker,None,
                        dict(request=e["request"],state=outcome.state,used="unassessed"))]
            if outcome.usable and outcome.state=="completed":
                # A later interruption can make a presented request unusable.
                # Keep native evidence eligible until the elected frame actually
                # completes, just like the rest of the image lane accounting.
                from .workspace import seen
                for card in part.get("native_cards", []):
                    k=seen(e["thread"],card["id"])
                    old_card=j.get("access",k)
                    updates.append(change("access",k,old_card,dict(consumer=e["role"],
                        thread=e["thread"],request=e["request"],ref=card["ref"],
                        at=j.clock(),hash=card["hash"],state="presented")))
            if outcome.usable and outcome.state=="completed" and part.get("fair"):
                claim=part["fair"]
                old=j.get("cursor",claim["id"])
                previous=old.data["debt"] if old else {}
                served=set(claim["served"])
                debt={k:min(DEBT_CAP,previous.get(k,0)+1)
                      for k in claim["eligible"] if k not in served}
                updates.append(change("cursor",claim["id"],old,
                                      dict(debt=debt,request=e["request"])))
            j.emit("workspace.consumed",updates,[unit.ref,*part["refs"]],
                   facts=dict(cognition_image=True,consumer=e["role"],
                              stage="presented",result=outcome.state))
