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
from .threads import Threads, workset_impression_stale, note_live, presented_material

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

    def _memory(self, authorized, query, *, include_intentions=False):
        j = self.j
        # The bounded ranker should spend its slots on eligible worksets,
        # not blank notebooks, out-of-scope material, or paired followups.
        # The snapshot already carries the trusted workset/thread IDs; no
        # per-row historical attachment reads or encoder calls in this filter.
        fields=("note","page","draft","position")
        from .common_workspace import current_intention, intention_text, research_source_current
        def intended(tid,w):
            if not include_intentions:
                return None
            t=j.get("thread",tid)
            return current_intention(j,t,w,authorized)
        eligible=((tid,w) for tid,w in j.items("workset").items()
                  if set(w.domains)<=authorized and not j.get("followup",tid)
                  and research_source_current(self.g,w)
                  and note_live(j,w.data)
                  and (w.data["material"].get("impression")
                       or any(w.data["material"].get(f) for f in fields)
                       or intended(tid,w)))
        rows=nlargest(memory.MAX_RECORDS*memory.MAX_PAGES,eligible,key=lambda item:j.events[item[1].ref]["seq"])
        candidates = []
        domains = {}
        versions = {}
        intent_refs = {}
        from .threads import image_recall_current
        indexed_keys=set()
        def add(thread,w,types=None):
            if not image_recall_current(j,w.ref,thread,authorized):
                return
            event = j.events[w.ref]
            data = w.data["material"]
            versions[w.ref]=thread
            claim=data.get("impression")
            for field in fields:
                if field in data and (types is None or "workset" in types):
                    candidates.append(dict(ref=w.ref, kind="workset", text=data[field],
                                           when=event["ingested"], status="active",
                                           bridge=(dict(ref=w.ref,kind="impression") if claim else None)))
                    domains[(w.ref,"workset")] = set(w.domains)
                    break
            if claim and (types is None or "impression" in types):
                trust = tuple(dict(ref=ref,kind="workset",relation=kind)
                              for kind in ("supports","challenges") for ref in claim[kind])
                candidates.append(dict(ref=w.ref,kind="impression",text=claim["cue"]+" "+claim["statement"],
                                       links=list(trust),status=("superseded" if workset_impression_stale(j,w.data)
                                                                 else claim["assessment"]),
                                       when=event["ingested"]))
                domains[(w.ref,"impression")] = set(w.domains)
            if types is None and (intent:=intended(thread,w)):
                t=j.get("thread",thread,required=True)
                candidates.append(dict(ref=w.ref,kind="intention",thread_ref=t.ref,
                                       text=intention_text(intent),when=event["ingested"],status="active"))
                domains[(w.ref,"intention")] = set(w.domains+t.domains)
                intent_refs[w.ref]=t.ref
        for thread,w in rows:
            add(thread,w)
        cap=memory.MAX_RECORDS*memory.MAX_PAGES
        recent=candidates[:cap]
        recent_keys={(x["ref"],x["kind"]) for x in recent}
        candidates=[]
        index=getattr(getattr(j,"intent_index",None),"facts",None)
        if index is not None:
            from .current_fact_index import fact_texts, MAX_INDEX_CANDIDATES
            words=memory._norm(query).strip().split()
            checked={}
            # Hard total budget for additional old-source coordinate reads:
            # exact, semantic page, cached semantic, and link expansion share it.
            def verified_text(coordinate):
                key=coordinate.coordinate()
                if key in checked:
                    return checked[key][2] if checked[key] else None
                if len(checked)>=MAX_INDEX_CANDIDATES:
                    return None
                checked[key]=None
                t,w=j.get("thread",coordinate.thread),j.get("workset",coordinate.thread)
                if (not t or not w or w.ref!=coordinate.ref or not research_source_current(self.g,w) or
                        j.events.get(w.ref,{}).get("seq")!=coordinate.seq or
                        set(t.domains+w.domains)!=set(coordinate.domains) or
                        not set(coordinate.domains)<=authorized or
                        not image_recall_current(j,w.ref,coordinate.thread,authorized)):
                    return None
                claim=w.data["material"].get("impression")
                if coordinate.kind=="impression" and (not claim or workset_impression_stale(j,w.data)):
                    return None
                text=fact_texts(w.data).get(coordinate.kind,"")
                if not text:
                    return None
                checked[key]=(t,w,text)
                return text

            def add_old(coordinate,exact=False):
                key=(coordinate.ref,coordinate.kind)
                if key in recent_keys or key in indexed_keys or len(candidates)>=cap:
                    return
                text=verified_text(coordinate)
                if not text or exact and not all(word in memory._norm(text[:memory.MAX_SOURCE_CHARS]) for word in words):
                    return
                _,w,_=checked[coordinate.coordinate()]
                before=len(candidates)
                add(coordinate.thread,w,{coordinate.kind})
                if len(candidates)==before:
                    return
                if candidates[-1]["status"]=="superseded":
                    candidates.pop()
                    return
                indexed_keys.add(key)

            try:
                older=index.lookup(query,authorized)
            except (Rejected,TypeError,ValueError,KeyError,AttributeError):
                older=()  # an untrusted accelerator cannot change the fallback
            for coordinate in older:
                add_old(coordinate,exact=True)

            # New bounded pages extend the existing local encoder beyond the
            # recent window. No remote fallback and no full cached-vector scan.
            if (self.memory_encoder is not None and len(checked)<MAX_INDEX_CANDIDATES
                    and index.count(authorized)>sum(k[1]!="intention" for k in recent_keys)):
                try:
                    dense=index.semantic(query,authorized,self.memory_encoder,verified_text)
                except (TypeError,ValueError,KeyError,AttributeError):
                    dense=()
                for coordinate in dense:
                    add_old(coordinate)

            # Preserve authorized current support/challenge links even when an
            # old selected claim matches only semantically. Do not use the
            # query's semantics to grant citation rights or traverse stale claims.
            for record in tuple(candidates):
                for edge in record.get("links",())[:memory.MAX_LINKS]:
                    if len(checked)>=MAX_INDEX_CANDIDATES:
                        break
                    try:
                        linked=index.by_ref(edge["ref"],edge["kind"],authorized)
                    except (Rejected,TypeError,ValueError,KeyError,AttributeError):
                        linked=None
                    if linked is not None:
                        add_old(linked)
        # Both exact and semantic old candidates are authorized again by the
        # existing ranker. Total typed candidates and encoder page sizes unchanged.
        candidates=[*candidates,*recent][:cap]
        def current(ref,kind):
            if ((ref,kind) not in domains or not domains[(ref,kind)]<=authorized
                    or not image_recall_current(j,ref,versions[ref],authorized)):
                return False
            if self.g.grant.research_inbox and not research_source_current(self.g,j.get("workset",versions[ref])):
                return False
            if (ref,kind) in indexed_keys:
                t=j.get("thread",versions[ref]); w=j.get("workset",versions[ref])
                if not t or not w or not set(t.domains+w.domains)<=authorized:
                    return False
            if kind=="intention":
                t=j.get("thread",versions[ref])
                w=j.get("workset",versions[ref])
                return bool(t and t.ref==intent_refs.get(ref) and intended(versions[ref],w))
            if kind=="impression":
                record=j.get("workset",versions[ref])
                claim=record.data["material"].get("impression")
                return bool(claim and not workset_impression_stale(j,record.data))
            return True
        return memory.propose(candidates, query, authorize=current,
                              encoder=self.memory_encoder,now=j.clock(),limit=3,hops=2,
                              pages=memory.MAX_PAGES)

    def frame(self, inv, profile, *, slots=3, byte_cap=3200):
        if getattr(self.g,"common_attention",False):
            from .common_workspace import frame
            return frame(self.g.compiler.workspace,inv,profile,slots,byte_cap)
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
        presented=set()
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
        query=" ".join(x for x in (t.data["topic"],t.data["goal"],presented_material(j,w.data).get("note")) if x)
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
            from .workspace import seen
            # Any provider can rebuild from cold after compilation. Keep
            # still-elected world rows eligible; a presentation receipt
            # cannot prove the previous prefix survives this request.
            for native_id, r in self.g.compiler.workspace.visible(
                    inv.thread,profile,role=inv.role,current=True):
                d=r.data["content"]
                if d["kind"] in WORLD_KINDS:
                    body=dict(d["data"],source_refs=d["refs"])
                    # A receipt is a tie-breaker, not a reason to hide the row
                    # on a cold request. Under pressure let new measurements
                    # compete before a previously shown result or impression.
                    previous_card=j.get("access",seen(inv.thread,native_id))
                    shown=(previous_card and previous_card.data["ref"]==r.ref
                           and previous_card.data.get("consumer")==inv.role
                           and previous_card.data.get("state")=="presented")
                    priority=.70 if shown else .71 if d["kind"]=="impression" else .72
                    cid=add(d["kind"],[r.ref],body,priority,dependency=r.data["dependencies"])
                    if cid:
                        origins[cid]=dict(id=native_id,ref=r.ref,hash=hashed(body))
                        if shown:
                            presented.add(cid)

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
        fair=key("image-fair",space)
        acknowledged=j.get("cursor",fair)
        delivered=set(acknowledged.data.get("recents",())) if acknowledged else set()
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
            # A prior synthesis can cover several notes. Let a new source
            # compete before re-presenting any covering set already delivered
            # in this thread, role and authorization scope.
            known=delivered.issuperset(refs)
            cid=add("recall",refs,hit,strength-.08 if known else strength,dependency=deps)
            if known and cid:
                presented.add(cid)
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
        # Preserve a resume nomination until its actual usable presentation,
        # not merely a frame compile or a capacity loss. The existing cursor's
        # deferred list is the only pending nomination; content stays in workset.
        prior_deferred=prior.get("deferred",[])
        def is_resume(item):
            return isinstance(item,dict) and item.get("kind")=="continuation"
        deferred=[item for item in prior_deferred if not is_resume(item)]
        if (inv.role=="monolith" and prior.get("segment") and
                (prior["segment"]!=inv.segment or any(is_resume(x) for x in prior_deferred))):
            continuation=w.data["material"].get("continuations",[])
            if continuation:
                cid=add("continuation",[w.ref],dict(last=continuation[-1],version=w.version),.8)
                if cid:
                    deferred.append(dict(kind="continuation",id=cid,ref=w.ref))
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
                        bytes_budget=byte_cap,lane_age=debt,native=origins,presented=presented)
        groups=fanout(election,{inv.role:allowed})[inv.role]
        cards=[card for group in groups for card in group["cards"]]
        refs=sorted({ref for card in cards for ref in card["refs"]})
        deps={k:v for c in cards for k,v in revisions.get(c["id"],{}).items()}

        state=dict(segment=inv.segment, selected=[v["id"] for v in cards],
                   history=prior.get("history",[]),deferred=deferred,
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
        if not self.g.multi_reflections:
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
            if self.g.multi_reflections and event["kind"]=="inbox.ingested":
                from .grounded_motivation import observation
                from .inbox import stream_fence
                current=observation(j,ref,allowed)
                if not current:
                    return False
                source,_=current
                stream=key("segment",source["source"],source["segment"])
                if stream_fence(stream) in self.g.inbox.deps.pending:
                    return False
            if event["kind"] in ("workset.committed","thread.created"):
                tid=j.detail(ref)["facts"]["thread"]
                row=j.get("workset",tid)
                if not row or row.ref!=ref or j.get("followup",tid):
                    return False
                claim=row.data["material"].get("impression")
                if claim and workset_impression_stale(j,row.data):
                    return False
        return True

    def fresh_plan(self,row,active,marker,allowed):
        if (marker.get("recorded_intention") and self.g.controls.status("monolith") or
                not self.fresh_refs(active["refs"],allowed)):
            return False
        if "care_wake" in marker:
            from .care_wake import current
            return current(self.g.compiler.workspace, row, active, marker, allowed)
        from .grounded_intention import active_current
        tid=active["thread"]
        if self.g.cfg.h02_dynamics and active["kind"]=="probe":
            # Exact still-current signed estimate, never authority for an
            # external action or a verified outcome.
            t,w=self.j.get("thread",tid),self.j.get("workset",tid)
            planned=self.h02_probes(t,w,allowed,admission=False) if t and w else ()
            if not any(asdict(p)==dict(active,refs=tuple(active["refs"])) for p in planned):
                return False
        if self.g.multi_reflections and active["reason"]=="explore_grounded_relation":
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
                                  "interrupted" if resume else "unknown") if self.g.multi_reflections else
                 motivation.settle(state,proposal,j.clock()//1000,
                                  "interrupted" if resume else "unchanged"))
            label="recovered" if resume else "discarded"
            saved=dict(history=self._history_rows(new.history[-32:]),
                       deferred=[asdict(h) for h in new.deferred[-16:]],active=None,
                       recovery=label)
            refs=[row.ref,*seen[-8:]]
            if owns and not list(self.g.inbox.relevant(tid)):
                rearm = None
                if (prior is not None and not seen and w.ref == marker.get("workset")
                        and not j.get("migration", tid) and not j.get("followup", tid)):
                    from .care_wake import before_service_retry
                    rearm = before_service_retry(self.g, row, active, marker)
                if rearm:
                    label = saved["recovery"] = "care_not_started"
                Threads(j).transition(tid,t.version,"dormant","background_"+label,
                                      refs=refs,image_cursor=(row,saved),image_access=rearm)
            else:
                j.emit("workspace.consumed",[change("cursor",key("image-dmn",j.control.root),row,saved)],
                       refs,facts=dict(cognition_image=True,source="background",outcome=label))
            return label

    def h02_probes(self,t,w,allowed,*,admission=True):
        if not self.g.cfg.h02_dynamics or self.g.grant.research_inbox or not t or not w:
            return ()
        j=self.j
        deck=j.get("cursor",key("image-probe-deck",j.control.root))
        if not deck or not set(deck.domains)<=set(allowed) or not self.fresh_refs(deck.data["refs"],allowed):
            return ()
        tid=t.data["id"]
        im=w.data["material"].get("impression",{})
        work_refs=tuple(dict.fromkeys((w.ref,*im.get("supports",()),*im.get("challenges",()))))
        hs=tuple(motivation.Hypothesis(h["id"],h["weight"],tuple(h["refs"])) for h in deck.data["hypotheses"])
        from .grounded_motivation import probe_identity
        out=[]
        for raw in deck.data["probes"]:
            if raw["thread"]!=tid or raw["scope"]!=j._domain:
                continue
            refs=tuple(dict.fromkeys((*work_refs,deck.ref,*raw["refs"],*(r for h in hs for r in h.refs))))
            if not self.fresh_refs(refs,allowed): continue
            p=motivation.Probe(probe_identity(raw,deck.data["hypotheses"],work_refs),j._domain,tid,tuple(tuple(x) for x in raw["likelihoods"]),raw["cost"],refs)
            gain=motivation.information_gain(hs,p)
            if gain>=.02 and 0<=p.cost and (not admission or p.cost<=self.g.ledger.remaining()-1):
                out.append(motivation.Proposal("probe",j._domain,tid,p.id,refs,gain,p.cost,"distinguishes_rivals"))
        return tuple(out)

    def idle_candidates(self):
        """Read-only grounded producer proposal, before any runnable transition."""
        j=self.j
        if self.g.draining or self.g.active or self.g.ledger.pending():
            return ()
        if self.g.multi_reflections and (self.g.admitting or self.g.queue or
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
        if self.g.reflections or self.g.grant.research_inbox:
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
            if self.g.reflections or self.g.grant.research_inbox:
                pinned=j.get("session",session_key(tid,"monolith"))
                if (tid in blocked or t.data.get("eligible_at") and j.clock()<t.data["eligible_at"]
                        or pinned and providers.get(pinned.data["provider"],{}).get("left",0)<=0):
                    continue
            im=w.data["material"].get("impression",{})
            refs=tuple(dict.fromkeys([w.ref,*im.get("supports",[]),*im.get("challenges",[])]))
            if len(refs)>=2 and self.fresh_refs(refs,allowed):
                wander=motivation.Wander(key("image-idle-wander",tid),j._domain,tid,1,refs)
                if self.g.multi_reflections:
                    from .grounded_motivation import relation
                    if pair:=relation(j,t,w,allowed):
                        ident,roots=pair
                        if any(h.scope==j._domain and h.id==ident and h.tried_pair for h in state.history):
                            continue
                        wander=motivation.Wander(ident,j._domain,tid,1,roots,
                                                reason="explore_grounded_relation")
                        refs=roots
            elif ((self.g.common_attention or self.g.reflections) and not self.g.controls.status("monolith")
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
        if not self.g.grant.research_inbox and deck and set(deck.domains)<=allowed:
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
        if not self.g.multi_reflections:
            proposals=(motivation.propose(resources,state,hypothesis,probes,tuple(wanders)),)
        else:
            proposals=motivation.nominate(resources,state,hypothesis,() if self.g.cfg.h02_dynamics else probes,tuple(wanders))
            if self.g.cfg.h02_dynamics:
                proposals=tuple(proposals)+tuple(p for tid,t in selected.items()
                    for p in self.h02_probes(t,j.get("workset",tid),allowed)
                    if not any(h.scope==p.scope and h.id==p.id and (h.tried_pair or h.until>resources.now) for h in state.history))
            from .reflection_board import valid_feedback
            if self.g.dynamics:
                scores={p.id:self.g.dynamics.score(p) for p in proposals}
                proposals=tuple(p for p in proposals if scores[p.id] is not None)
                proposals=sorted(proposals,key=lambda p:(p.kind!="resume",-scores[p.id],p.thread,p.id))
            else:
                proposals=sorted(proposals,key=lambda p:(p.kind!="resume",
                       -motivation.interest(state,p,valid=lambda r:valid_feedback(self.g,r,allowed)),p.thread,p.id))
        result=[]
        admitted=set()
        for outcome in proposals:
            if outcome.kind=="noop":
                continue
            probe=self.g.cfg.h02_dynamics and outcome.kind=="probe"
            identity=(outcome.thread,outcome.id) if probe else outcome.thread
            if self.g.multi_reflections and ((outcome.kind not in ("wander","resume") and not probe) or identity in admitted):
                continue
            admitted.add(identity)
            result.append((current,state,selected[outcome.thread],outcome))
            if len(result)>=4:
                break
        return tuple(result)

    def idle_candidate(self):
        candidates=self.idle_candidates()
        return candidates[0] if candidates else None

    def idle(self, *, include_care=False):
        if self.g.cfg.h02_local_only: return None
        j=self.j
        self.g.controls.check("monolith")
        with j._mutex:
            return self._activate_idle(include_care=include_care)

    def _activate_idle(self, *, include_care=False):
        j=self.j
        candidates=self.idle_candidates()
        allow_care = (include_care and self.g.common_attention and self.g.multi_reflections
                      and not self.g.reflections and self.g.care_review_epoch
                      and not self._idle_state()[1].get("active"))
        if not candidates and not allow_care:
            return None
        candidate=candidates[0] if candidates else None
        care = None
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
        elif self.g.common_attention:
            from .common_workspace import selected_reflection,reflection_id
            board=self.g.compiler.workspace
            if self.g.multi_reflections:
                selected=j.get("cursor","board")
                if not selected:
                    return None
                # Activate the first actually elected internal nominee; never
                # a producer-local winner after board capacity excludes it.
                order={ident:n for n,ident in enumerate(selected.data["selected"])}
                eligible={reflection_id(c[-1].thread, asdict(c[-1])): c
                          for c in candidates if selected_reflection(board, c[-1].thread, c[-1])}
                if allow_care:
                    from .care_wake import offer
                    idle, _, state = self._idle_state()
                    allowed = set(self.g.grant.backends[self.g.grant.primary].domains)
                    for ident in order:
                        row = j.get("workspace", ident)
                        if ident in eligible:
                            candidate = eligible[ident]
                            break
                        hit = offer(board, ident, row, allowed)
                        if hit:
                            t, proposal = hit
                            candidate = idle, state, t, proposal
                            care = ident, row.ref
                            break
                    else:
                        return None
                elif eligible:
                    candidate = eligible[min(eligible, key=order.__getitem__)]
                else:
                    return None
            elif not selected_reflection(board,candidate[-1].thread):
                return None
        current,state,t,outcome=candidate
        saved=dict(history=self._history_rows(state.history),deferred=[asdict(x) for x in state.deferred],
                   active=asdict(outcome),activation=dict(epoch=j.epoch,grant=j.grant,
                            through=len(j.order)+1,at=j.clock(),workset=j.get("workset",outcome.thread,required=True).ref))
        from .grounded_intention import eligible as intention_eligible, source as intention_source, possible as intention_possible
        w=j.get("workset",outcome.thread,required=True)
        allowed=set(self.g.grant.backends[self.g.grant.primary].domains)
        proof=intention_source(j,t,w,allowed) if (self.g.reflections or self.g.common_attention) and intention_possible(j,current,state,t,w) else None
        if proof and tuple(outcome.refs)==proof and intention_eligible(j,current,state,t,w,proof,allowed):
            saved["activation"]["recorded_intention"]=list(proof)
        access = None
        if care:
            saved["activation"]["care_wake"] = list(care)
            before = j.get("access", outcome.id)
            access = outcome.id, before, dict(thread=outcome.thread, ref=care[1],
                                              retry_used=before is not None)
        refs=list(outcome.refs)
        if self.g.native_reflections:
            from .native_reading import previous
            before=previous(j,outcome.thread)
            if (before and before.data.get("segment") and set(before.domains)<=allowed
                    and before.data.get("thread")==outcome.thread):
                saved["activation"]["before_service"]=before.data["segment"]
                refs.append(before.ref)
        Threads(j).transition(outcome.thread,t.version,"runnable",outcome.reason,
                              refs=refs,image_cursor=(current,saved),image_access=access)
        return outcome.thread

    def register_probes(self, hypotheses, probes, *, inquiry_criteria=()):
        """Trusted test/operator input; values are hypotheses, never actions."""
        j=self.j
        self.g.controls.check("monolith")
        require(len(hypotheses)<=8 and len(probes)<=8,"image_probe_size")
        if self.g.cfg.h02_dynamics:
            from ..codec import uid
            require(all(uid(p.id) and motivation.information_gain(tuple(hypotheses),p)>=0 and
                        0<=p.cost<=self.g.grant.calls for p in probes),"h02_probe_shape")
        hs=[asdict(h) for h in hypotheses]
        ps=[asdict(p) for p in probes]
        if self.g.cfg.h02_dynamics:
            hs=sorted([dict(h,refs=sorted(set(h["refs"]))) for h in hs],key=lambda h:h["id"])
            ps=sorted([dict(p,refs=sorted(set(p["refs"])),likelihoods=sorted(p["likelihoods"])) for p in ps],key=lambda p:p["id"])
        refs=sorted({x for row in (*hs,*ps) for x in row["refs"]})
        allowed=set(self.g.grant.backends[self.g.grant.primary].domains)
        require(bool(refs) and all(x in j.events and set(j.events[x]["domains"])<=allowed for x in refs)
                and all(p["scope"]==j._domain and j.get("workset",p["thread"]) for p in ps),
                "image_probe_scope")
        k=key("image-probe-deck",j.control.root)
        prior=j.get("cursor",k)
        saved=dict(hypotheses=hs,probes=ps,refs=refs)
        if inquiry_criteria:
            from .probe_inquiries import bind_criteria
            saved['inquiries']=bind_criteria(self,ps,inquiry_criteria)
        if self.g.cfg.h02_dynamics and prior:
            from ..codec import canonical
            if canonical(prior.data)==canonical(saved): return prior.ref
        return j.emit("workspace.proposed",[change("cursor",k,prior,saved)],refs,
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
        if self.g.multi_reflections:
            from .grounded_motivation import covered_feedback,covered_probe_feedback
            if label=="unchanged":
                if self.g.native_reflections:
                    from .native_reading import verified_pair
                    label,feedback=verified_pair(self.g,row,v,old.get("activation",{}),signed,allowed) if v and completed else ("unknown",())
                elif v and completed and self.g.cfg.h02_dynamics and proposal.kind=="probe":
                    deck=j.get("cursor",key("image-probe-deck",j.control.root))
                    label,feedback=covered_probe_feedback(j,row,v,old.get("activation",{}),service,check_refs,allowed,deck)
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
                 if self.g.multi_reflections else motivation.settle(new,original,j.clock()//1000,"unchanged"))
        if self.g.multi_reflections and proposal.kind=="resume" and completed and not interrupted:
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
        care = bool(v and old.get("activation", {}).get("care_wake"))
        if ((interrupted or care) and not pending and t.data["state"]=="runnable" and not t.data["waiting"]
                and not list(self.g.inbox.relevant(thread))):
            reason = "care_opportunity_returned" if care else "background_interrupted"
            Threads(j).transition(thread,t.version,"dormant",reason,refs=refs,image_cursor=(row,saved))
            return
        j.emit("workspace.consumed",[change("cursor",key("image-dmn",j.control.root),row,saved)],refs,
                 facts=dict(cognition_image=True,source="background",outcome=label,
                            semantic_quality="unassessed",workset_changed=modified,
                            **({"feedback_kind":("verified_probe_information" if feedback and proposal.kind=="probe" else
                                  "verified_observation_change" if label=="useful" else
                                  "verified_observation_equal" if feedback else label)}
                               if self.g.multi_reflections else {})))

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
            shared=([x for x in packet.manifest["included"] if x["kind"]=="shared_workspace"]
                    if self.g.cfg.common_projection else [])
            tracker=key("image-compute-receipt",e["request"])
            if not (part or shared) or j.get("cursor",tracker):
                return
            updates=[change("cursor",tracker,None,
                        dict(request=e["request"],state=outcome.state,used="unassessed"))]
            if outcome.usable and outcome.state=="completed":
                retired=self._retire_presented_continuation(e,part) if part else None
                if retired:
                    updates.append(retired)
                # A later interruption can make a presented request unusable.
                # Keep native evidence eligible until the elected frame actually
                # completes, just like the rest of the image lane accounting.
                from .workspace import seen
                # Aliased shared proofs already have the exact native origin;
                # direct shared carriers add their own actual manifest hash once.
                cards={x["id"]:x for x in (part or {}).get("native_cards", [])}
                for material in shared:
                    view=material["view"]
                    cards.setdefault(view["card"],dict(id=view["card"],ref=view["card_ref"],hash=material["hash"]))
                for card in cards.values():
                    k=seen(e["thread"],card["id"])
                    old_card=j.get("access",k)
                    updates.append(change("access",k,old_card,dict(consumer=e["role"],
                        thread=e["thread"],request=e["request"],ref=card["ref"],
                        at=j.clock(),hash=card["hash"],state="presented")))
            if outcome.usable and outcome.state=="completed" and part and part.get("fair"):
                claim=part["fair"]
                old=j.get("cursor",claim["id"])
                previous=old.data["debt"] if old else {}
                served=set(claim["served"])
                debt={k:min(DEBT_CAP,previous.get(k,0)+1)
                      for k in claim["eligible"] if k not in served}
                # Only references from the accepted signed frame count.
                # Revisions have distinct coordinates. Bound retention even
                # across repeated recompilations and long-running threads.
                prior=old.data.get("recents",()) if old else ()
                delivered=list(dict.fromkeys([*part.get("recall_sources",{}),*prior]))[:SCOPED_LIMIT]
                updates.append(change("cursor",claim["id"],old,
                                      dict(debt=debt,request=e["request"],recents=delivered)))
            refs=list(dict.fromkeys([unit.ref,*(part or {}).get("refs",()),
                                     *(r for x in shared for r in x["refs"])]))
            j.emit("workspace.consumed",updates,refs,
                   facts=dict(cognition_image=True,consumer=e["role"],
                              stage="presented",result=outcome.state))
