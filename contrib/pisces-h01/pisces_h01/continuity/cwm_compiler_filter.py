"""Compile-time CWM filter, opt-in trusted local attachment only.
No new grant, writer, scheduler, facts, or post-serialization mutation.
Scope: canonical supported file snapshot from one configured native observer.
"""
from ..codec import Rejected,canonical,parse,require,key,public_data
from .journal import parents
from .cwm_read_service import NativeCWMRead,_source

class CWMCompilerFilter:
    def __init__(self,runtime,observer_source):
        self.r=runtime;self.source=observer_source
    def bind(self,compiler,inv,binding):
        # Only the original common scoped monolith path has been validated.
        if inv.role!="monolith" or not compiler.cfg.common_projection or binding.get("read_test") or compiler.workspace is None:
            return None
        reader=NativeCWMRead(compiler.workspace,self.r,compiler.control,inv,binding,observer_source=self.source)
        return _Bound(reader,self.source)

class _Bound:
    def __init__(self,reader,source):
        self.reader=reader;self.source=source
    def recognized(self,obs):
        if obs.get("source")!=self.source:return False
        try:v=parse(obs.get("content"),4096)
        except (Rejected,ValueError,TypeError):return False
        return type(v)is dict and v.get("kind")=="instrumented_observation"and v.get("status")=="observed_snapshot"
    def current(self,rec):
        """Existing authorized candidate/card only, never a caller-provided arbitrary ref."""
        try:
            j,g,profile=self.reader._context();o=rec.data["observation"]
            self.reader.authorize(o)
            stream=key("segment",o["source"],o["segment"])
            head=j.get("stream",stream)
            require(head and head.data=={"id":head.data["id"],"phase":o["phase"],"revision":o["revision"]}and
                    j.get("inbox",head.data["id"])==rec and self.reader.inv.thread in o["threads"]and
                    o["phase"] in ("final","edited")and o["coverage"]=="sample","cwm_current_inbox")
            event=j.events.get(rec.ref)
            require(event and event["kind"]=="inbox.ingested"and event["mode"]=="actual"and event["branch"]==j.control.root,"cwm_signed_inbox")
            profile.allows(set(rec.domains)|set(head.domains)|set(event["domains"]),self.reader.inv.role)
            detail=j.detail(rec.ref);refs=list(o["refs"])
            require(len(refs)==2 and len(set(refs))==2 and parents(event,detail)==refs,"cwm_exact_inbox_parents")
            exact=[x for x in detail["changes"]if x["collection"]=="inbox"and x["id"]==head.data["id"]]
            require(len(exact)==1 and exact[0]["expected"]==0 and exact[0]["data"]==rec.data,"cwm_inbox_signed_value")
            a,b=_source(self.reader.r,refs[0],"version"),_source(self.reader.r,refs[1],"rule")
            require(a["object"]==b["object"]and a["file_sha"]==b["file_sha"],"cwm_mixed_source_revision")
            text=canonical(dict(kind="instrumented_observation",status="observed_snapshot",object=a["object"],
                                version=a["value"],rule=b["value"],sha256=a["file_sha"]))
            require(len(text)<=360 and text==o["content"],"cwm_complete_notice")
            public_data(text)
            return True
        except (Rejected,ValueError,KeyError,TypeError,AttributeError):
            # Local unsupported/stale snapshot must not suppress unrelated
            # records or stop cognition. Native integrity Fault is not caught.
            return False
    def delta(self,rec):
        o=rec.data["observation"]
        return not self.recognized(o) or self.current(rec)
    def broadcast(self,ident,row,actual_deltas):
        """Existing legacy selected row, not text search. An exact known
        common observation may be omitted; unrecognized/provenance-unknown
        rows stay at the original legacy policy boundary.
        """
        from . import common_workspace as common
        j=self.reader.board.j
        item=row.data["content"]
        if item["kind"]!="common_observation":return True
        head=j.get("stream",item["target"])
        rec=j.get("inbox",head.data["id"])if head else None
        if rec is None or not self.recognized(rec.data["observation"]):return True
        o=rec.data["observation"]
        if item["refs"]!=[rec.ref] or item["data"]!=dict(content=o["content"][:360],revision=o["revision"],phase=o["phase"]):return True
        proof=common.publication(self.reader.board,ident,row,self.reader.inv.thread)
        profile=self.reader.board.g.grant.backends[self.reader.binding["provider"]]
        if not proof or not common.eligible(self.reader.board,ident,row,self.reader.inv.thread,self.reader.inv.role,set(profile.domains)):return True
        if not self.current(rec):return False
        return not any(d["ref"]==rec.ref and d.get("content")==item["data"]["content"]for d in actual_deltas)
    def frame(self,frame,actual_deltas):
        if not frame or not frame.get("common_projection"):return frame
        from . import common_workspace as common
        j=self.reader.board.j
        submitted={x["ref"]:x.get("content")for x in actual_deltas}
        cards=[];origins=[]
        for card,origin in zip(frame["cards"],frame["native_cards"],strict=True):
            row=j.get("workspace",origin["id"])
            rec=None
            if row and row.data["content"]["kind"]=="common_observation":
                head=j.get("stream",row.data["content"]["target"])
                if head:rec=j.get("inbox",head.data["id"])
            if rec and self.recognized(rec.data["observation"]):
                # Match actual already selected signed carrier; do not add,
                # reelect, or rewrite cards, including when delta does not fit.
                proof=common.publication(self.reader.board,origin["id"],row,self.reader.inv.thread)
                if not proof or common.carrier(origin["id"],row,self.reader.inv.thread,proof)!=(card,origin):continue
                if not self.current(rec):continue
                if submitted.get(rec.ref)==card["body"].get("content"):continue
            cards.append(card);origins.append(origin)
        if len(cards)==len(frame["cards"]):return frame
        # Only recognized observation cards removed. Other metadata and
        # dependency superset remain intact. Native common.validate/live
        # require refs to equal actual retained cards, so do not add dropped
        # refs to this presentation proof; compiler separately keeps fences.
        return dict(frame,cards=cards,native_cards=origins,refs=sorted({r for c in cards for r in c["refs"]}))
