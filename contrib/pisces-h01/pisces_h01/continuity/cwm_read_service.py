"""Proposed native continuity CWM read service (Codex review scaffold).
No FixtureAuthority, research DB, Boundary token, new permission, writes,
model call, workset, scheduler or native fact. Invoke only from existing
trusted compiler owner with actual Invocation/binding and native read session.
Initial supported semantic type: current signed file snapshot version/rule.
Historical native recall remains existing authorized recall/native_recall.
"""
from ..codec import Rejected,canonical,hashed,require,key,public_data
from .. import events,belief
from . import common_workspace as common
from .journal import parents
from .context import Invocation

SCHEMA="pisces.cwm.native-read/1"
def _digest(value):return hashed(value)
def _wire(value):return len(canonical(value).encode("utf-8"))
def _no(reason):return dict(schema=SCHEMA,status="unavailable",reason=reason,authority=None,
                            presented=False,dispatch_authorized=False)
def _source(r,ref,field):
    """Exact existing native latest belief, not a new fact or a raw arbitrary
    ID reader. Only called after current ordinary Inbox carrier admission."""
    store=r.store;control=store.control;row=store.ref(ref)
    require(row["branch"]==control.root and row["kind"]=="h01","cwm_source_root")
    raw=events.verify(control,store.adapter.original(store.db,ref));p=raw["payload"];d=p.get("detail",{})
    require(raw["kind"]=="h01.observation.recorded" and raw["mode"]=="actual" and raw["producer"]=="observer"
            and raw["branch_id"]==raw["identity_id"] and p.get("matcher")=="file/v1"and p.get("covered")
            and d.get("exists")and d.get("field")==field and "value"in d and "sha256"in d,"cwm_source_observer")
    prop=dict(predicate="file.field",args=[p["object"],field,d["value"]],scope="latest:world")
    q=belief.query(store.db,{"prop":prop})
    require(q["status"]=="supported"and not q.get("truncated"),"cwm_current_belief")
    n=q["nodes"][q["atom"]];summary=n["summary"];positive=set(summary.get("positive",()))
    witness={x["id"]for x in n["evidence"]if x["id"]in positive and x["active"]
             and x["class"]=="instrumented_observation"and x["owner"]=="observer"and x["access_scope"]=="identity"
             and x["ref_step"]==ref and x["created_ref"]==ref}
    require(not summary.get("incomplete")and witness and positive==witness,"cwm_exact_current_witness")
    rev=store.db.execute("SELECT revision_ref FROM beliefs WHERE atom=?",(q["atom"],)).fetchone()
    require(rev is not None and rev[0],"cwm_belief_revision")
    return dict(ref=ref,field=field,value=d["value"],object=p["object"],file_sha=d["sha256"],
                occurred_at=raw["occurred_at"],event_digest=_digest(raw),belief_atom=q["atom"],
                belief_revision=rev[0],evidence=sorted(witness))

class NativeCWMRead:
    """Read-only compiler-side candidate. Does not acquire grants or sessions.
    Source provenance is admitted by native selected common carrier, then
    rechecked directly against actual World/Belief and original signed probe.
    Scope remains native profile labels. No invented CWM token.
    """
    def __init__(self,board,runtime,controls,inv,binding,*,observer_source,slots=3,byte_cap=3200):
        require(isinstance(inv,Invocation),"cwm_invocation")
        self.board=board;self.r=runtime;self.controls=controls;self.inv=inv;self.binding=binding
        self.observer_source=observer_source;self.slots=slots;self.byte_cap=byte_cap
        # observer_source is trusted configured existing observer label, not
        # arbitrary LLM input or caller-granted permission.
    def _context(self):
        j,g=self.board.j,self.board.g
        require(self.r.store.control is j.control and self.controls.grant is g.grant and g.grant.id==j.grant and
                self.binding["thread"]==self.inv.thread and self.inv.role=="monolith" and
                g.common_attention and g.cfg.common_projection,"cwm_owner_invocation")
        self.controls.check(self.inv.role)
        profile=g.grant.backends[self.binding["provider"]]
        if j._domain != "synthetic":
            from .cwm_scope import checked
            checked(g, self.inv.thread)
        return j,g,profile
    def authorize(self, obs):
        j = self.board.j
        if j._domain != "synthetic":
            from .cwm_scope import checked
            from .cwm_sources import collect
            sources, _ = collect(self.r, checked(self.board.g, self.inv.thread))
            require(sources.permits(obs), "cwm_source_scope")
    def _coordinate(self,j,frame_event):
        # Internal freshness binding; does not authorize arbitrary source IDs.
        return dict(identity=j.control.root,native_cursor=int(self.r.store.db.execute("SELECT n FROM cursor").fetchone()[0]),
                    journal_cursor=j.cursor,epoch=j.epoch,grant=j.grant,thread=self.inv.thread,
                    provider=self.binding["provider"],frame=frame_event,fence=self.controls.fence(self.inv.role))
    def _selected(self,j,profile,frame):
        found=[]
        for card,origin in zip(frame["cards"],frame["native_cards"],strict=True):
            row=j.get("workspace",origin["id"])
            if not row or row.data["content"]["kind"]!="common_observation":continue
            c=row.data["content"];stream=c["target"];head=j.get("stream",stream)
            if not head:continue
            rec=j.get("inbox",head.data["id"])
            if not rec:continue
            o=rec.data["observation"]
            if o["source"]!=self.observer_source:continue
            self.authorize(o)
            # The ordinary native source_current/eligible/carrier chain already
            # controls election, current thread and permitted provider export.
            if not common.eligible(self.board,origin["id"],row,self.inv.thread,self.inv.role,set(profile.domains)):continue
            proof=common.publication(self.board,origin["id"],row,self.inv.thread)
            require(proof and common.carrier(origin["id"],row,self.inv.thread,proof)==(card,origin),"cwm_selected_carrier")
            require(c["refs"]==[rec.ref]and card["refs"]==[proof[0]]and card["body"]["source_refs"]==[rec.ref]
                    and head.data=={"id":head.data["id"],"phase":o["phase"],"revision":o["revision"]}
                    and stream==key("segment",o["source"],o["segment"]) and self.inv.thread in o["threads"]
                    and o["phase"]in("final","edited")and o["coverage"]=="sample","cwm_current_inbox")
            labels=set(rec.domains)|set(head.domains)|set(proof[1])
            event=j.events.get(rec.ref)
            require(event and event["kind"]=="inbox.ingested"and event["mode"]=="actual"and event["branch"]==j.control.root,"cwm_signed_inbox")
            labels.update(event["domains"]);profile.allows(labels,self.inv.role)
            detail=j.detail(rec.ref)
            refs=list(o["refs"])
            require(len(refs)==2 and len(set(refs))==2 and parents(event,detail)==refs,"cwm_exact_inbox_parents")
            exact=[x for x in detail["changes"]if x["collection"]=="inbox"and x["id"]==head.data["id"]]
            require(len(exact)==1 and exact[0]["expected"]==0 and exact[0]["data"]==rec.data,"cwm_inbox_signed_value")
            found.append((o,refs,rec.ref,origin["ref"],sorted(labels)))
        require(len(found)==1,"cwm_unique_selected_snapshot")
        return found[0]
    def _read(self,budget_bytes):
        require(type(budget_bytes)is int and 512<=budget_bytes<=65536,"cwm_budget")
        j,g,profile=self._context()
        with j._mutex:
            frame=common.frame(self.board,self.inv,profile,slots=self.slots,byte_cap=self.byte_cap)
            coord=self._coordinate(j,frame["event"])
            o,refs,inbox_ref,publication_ref,labels=self._selected(j,profile,frame)
            # No actor-supplied proposition/filter. Read the actual signed
            # observation's exact version/rule coordinates only.
            a,b=_source(self.r,refs[0],"version"),_source(self.r,refs[1],"rule")
            require(a["object"]==b["object"]and a["file_sha"]==b["file_sha"],"cwm_mixed_source_revision")
            notice=dict(kind="instrumented_observation",status="observed_snapshot",object=a["object"],
                        version=a["value"],rule=b["value"],sha256=a["file_sha"])
            text=canonical(notice);require(len(text)<=360 and o["content"]==text,"cwm_complete_notice")
            public_data(text)
            body=dict(schema=SCHEMA,status="current_observed_snapshot",scope=labels,
                      object=a["object"],version=a["value"],rule=b["value"],source_sha=a["file_sha"],
                      records=[a,b],source_refs=refs,pointer_chain=[publication_ref,inbox_ref,refs],
                      snapshot_digest=_digest(coord),source_digest=_digest([a,b]),budget_bytes=budget_bytes,
                      authority=None,presented=False,dispatch_authorized=False)
            out=dict(body,packet_digest=_digest(body));require(_wire(out)<=budget_bytes,"cwm_packet_budget")
            self._context();require(self._coordinate(j,frame["event"])==coord,"cwm_source_advanced")
            return out
    def read(self,*,budget_bytes=4096):
        try:return self._read(budget_bytes)
        except (Rejected,ValueError,KeyError,TypeError,AttributeError):return _no("local_source_unavailable")
    def validate(self,packet):
        """Fresh same-owner read before proposed use. No input.presented
        event or grant; existing native Compiler/Gateway own final admission.
        Cross-process change after read and before dispatch remains unproven."""
        try:
            if packet.get("schema")!=SCHEMA or packet.get("status")!="current_observed_snapshot":return _no("not_current_packet")
            require(packet.get("packet_digest")==_digest({k:v for k,v in packet.items()if k!="packet_digest"}),"cwm_packet_changed")
            fresh=self._read(packet["budget_bytes"])
            require(fresh==packet,"cwm_packet_changed")
            return fresh
        except (Rejected,ValueError,KeyError,TypeError,AttributeError):return _no("local_source_unavailable")
