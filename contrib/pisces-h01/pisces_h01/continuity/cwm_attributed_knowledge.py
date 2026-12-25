"""Optional attributed claim + observed knowledge read, original signed
Workspace only. Bound owner scope, no writes, truth promotion, semantic
regex, added rules or arbitrary actor refs. Grounded inference is held unless
a future adapter can verify every native rule/ground dependency. Ungrounded
model proposals are also held: signed approval is not permission to read the
original unauthenticated model request parent.
"""
from ..codec import Rejected,canonical,hashed,require,parse,public_data
from .. import events,world
from . import common_workspace as common
from .cwm_read_service import NativeCWMRead
from .cwm_observed_knowledge import _accepted,_facts
from .cwm_situation import SituationSource

SCHEMA="pisces.cwm.native-attributed-knowledge/1"
def _no(reason):return dict(schema=SCHEMA,status="unavailable",reason=reason,authority=None,presented=False,dispatch_authorized=False)

def _raw(r,ref):
    row=r.store.ref(ref)
    require(row["kind"]=="h01"and row["branch"]==r.control.root,"cwm_claim_source")
    e=events.verify(r.store.control,r.store.adapter.original(r.db,ref))
    require(e["event_id"]==ref and e["mode"]=="actual"and e["branch_id"]==e["identity_id"]==r.control.root,"cwm_claim_actual")
    return e

def _held(ref,why):
    return dict(source_ref=ref,status="held",category="unknown",reason=why,truth_verified=False)

def _withdrawal_parents(r, ref, claim, cited):
    """Verify cited reports withdrawn by this correction without presenting them."""
    verified = set()
    for parent in set(claim["payload"].get("withdraw", ())) & cited & set(claim["causal_refs"]):
        if not r.db.execute("""SELECT 1 FROM evidence WHERE id=? AND created_ref=?
                AND NOT active AND withdrawn_by=? AND owner='operator' AND access_scope='identity'
                AND class IN ('external_report','document_claim')""", (parent, parent, ref)).fetchone():
            continue
        original = _raw(r, parent)
        if original["kind"] == "h01.evidence.changed" and original["producer"] == "operator":
            verified.add(parent)
    return verified


def _claim(r,ref,e,allowed,*,cited):
    p=e["payload"];kind=e["kind"];root=r.control.root
    if not e.get("causal_refs"):return _held(ref,"missing_causal_parent")
    if kind=="h01.evidence.changed"and e["producer"]=="operator":
        if "prop"not in p:return _held(ref,"withdrawal_operation_not_claim")
        category=p.get("class")
        require(category in ("external_report","document_claim"),"cwm_claim_class")
        # A cited report withdrawn in the same event can verify the revision
        # without occupying a current report slot or entering the packet.
        missing = set(e["causal_refs"]) - {root, *allowed}
        if missing and not missing <= _withdrawal_parents(r, ref, e, cited):
            return _held(ref,"source_parent_not_admitted")
        who=p["source_id"]
    elif kind=="h01.belief.proposed"and e["producer"]=="model":
        if "prop"not in p:return _held(ref,"withdrawal_operation_not_claim")
        if p.get("grounds"):return _held(ref,"grounded_inference_closure_unverified")
        # A native model request is not an authenticated observation or
        # signed H01 source. Existing admitted raw set verifies signed H01
        # events only; a model approval does not authorize dereferencing
        # its original request. Until a legitimate exact scoped request
        # reader exists, hold even ungrounded proposals. No raw request read.
        return _held(ref,"model_request_parent_not_scoped")
    else:return _held(ref,"unsupported_native_source_type")
    # Exact existing materialized evidence row and typed atom.
    x=r.db.execute("""SELECT a.*,e.id AS eid,e.active AS eactive,e.polarity AS epolarity,e.class AS eclass,
        e.owner AS eowner,e.access_scope AS eaccess,e.source_id AS esource,e.ref_step AS parent,
        e.created_ref AS created,e.grounds AS grounds,length(b.summary) AS summary_len
        FROM evidence e JOIN atoms a ON a.id=e.atom LEFT JOIN beliefs b ON b.atom=a.id WHERE e.id=?""",(ref,)).fetchone()
    require(x and x["created"]==x["eid"]==ref and x["eclass"]==category and x["eaccess"]=="identity"and
            x["eowner"]==e["producer"]and x["parent"]==e["causal_refs"][0]and
            bool(x["epolarity"])==bool(p.get("polarity",True))and parse(x["grounds"])==[] and
            world.from_row(x)==world.atom(p["prop"],r.db),"cwm_claim_native_evidence")
    require(x["esource"]==("monolith"if category=="hypothesis"else who),"cwm_claim_source_label")
    # Never export normative reason, native engine revision/other sources,
    # possible real identity, or globally derived truth.
    record=dict(source_ref=ref,source_digest=hashed(e),evidence_ref=x["eid"],atom_ref=x["id"],
                category=category,attribution=who,producer=e["producer"],occurred_at=e["occurred_at"],
                observed_at=e["observed_at"],proposition=world.from_row(x),
                polarity="positive"if x["epolarity"]else "negative",
                status="active_attributed"if x["eactive"]else "historical_attribution_withdrawn",
                truth_verified=False,native_assessment="hypothesis_nonvoting"if category=="hypothesis"else "unresolved")
    return record

def _annotate(r,records):
    """An optional conservative *attributed* conflict/support read.
    Opponents/grounded rows never joined unless direct source and current
    evidence are already admitted to this exact output packet. No extra refs.
    """
    active={x.get("evidence_ref"):x for x in records if x.get("status")=="active_attributed"and x.get("category")in("external_report","document_claim")}
    for ref,x in active.items():
        row=r.db.execute("SELECT length(summary) FROM beliefs WHERE atom=?",(x["atom_ref"],)).fetchone()
        if not row or not row[0]or row[0]>32768:continue
        s=parse(r.db.execute("SELECT summary FROM beliefs WHERE atom=?",(x["atom_ref"],)).fetchone()[0],32768)
        roots=set(s.get("positive",()))|set(s.get("negative",()))|set(s.get("opposition",()))
        if not roots or ref not in roots or not roots<=set(active)or s.get("incomplete")or s.get("proofs"):continue
        if s["status"]=="contested":x["native_assessment"]="conflicting_attributed_reports"
        elif s["status"]in("supported","refuted"):x["native_assessment"]="native_attribution_"+s["status"]
    return records

class NativeAttributedRead:
    def __init__(self,board,runtime,controls,inv,binding,*,sources,slots=3,byte_cap=3200):
        require(type(sources)is tuple and 0<len(sources)<=4 and all(type(x)is SituationSource for x in sources)and
                len({(x.source,x.segment)for x in sources})==len(sources),"cwm_claim_mappings")
        self.sources=sources;self.reader=NativeCWMRead(board,runtime,controls,inv,binding,observer_source=sources[0].source,slots=slots,byte_cap=byte_cap)
    def _read(self,max_records,max_bytes):
        require(type(max_records)is int and 1<=max_records<=24 and type(max_bytes)is int and 512<=max_bytes<=16384,
                "cwm_claim_budget")
        j,g,profile=self.reader._context()
        from .cwm_scope import checked
        require(all(m.thread==self.reader.inv.thread and m.domain==j._domain and m.domain in profile.domains for m in self.sources),
                "cwm_claim_scope")
        with j._mutex:
            basis = checked(g, self.reader.inv.thread)
            cited = set(basis.refs) if basis else set()
            frame=common.frame(self.reader.board,self.reader.inv,profile,slots=self.reader.slots,byte_cap=self.reader.byte_cap)
            coord=self.reader._coordinate(j,frame["event"])
            mappings={(m.source,m.segment):m for m in self.sources};admitted={}
            for card,origin in zip(frame["cards"],frame["native_cards"],strict=True):
                row=j.get("workspace",origin["id"])
                if not row or row.data["content"]["kind"]!="common_observation":continue
                head=j.get("stream",row.data["content"]["target"]);rec=j.get("inbox",head.data["id"])if head else None
                if not rec:continue
                o=rec.data["observation"];k=(o["source"],o["segment"]);m=mappings.get(k)
                if not m or k in admitted or o["domain"]!=m.domain or o["threads"]!=[m.thread]:continue
                try:
                    accepted=_accepted(j,profile,self.reader,card,origin,m.source)
                    if accepted:admitted[k]=accepted
                except (Rejected,ValueError,KeyError,TypeError,AttributeError):continue
            allowed={ref for c in admitted.values()for ref in c["refs"]}
            # Verify the entire admitted raw set FIRST, excluding invalid
            # source coordinates from any dependent source closure.
            verified={}
            for ref in sorted(allowed):
                try:verified[ref]=_raw(self.reader.r,ref)
                except (Rejected,ValueError,KeyError,TypeError,AttributeError):pass
            sources=[];all_claims=[];remaining=max_records
            for m in self.sources:
                k=(m.source,m.segment);c=admitted.get(k)
                if c is None:sources.append(dict(source=m.source,segment=m.segment,status="unavailable"));continue
                items=[];omitted=0
                for ref in c["refs"]:
                    if remaining<=0:omitted+=1;continue
                    remaining-=1  # charge each claim/held/observation wrapper
                    if not ref in verified:items.append(_held(ref,"source_not_verified"));continue
                    e=verified[ref]
                    try:
                        if e["kind"]=="h01.observation.recorded":
                            part=_facts(self.reader.r,ref,remaining)
                            remaining-=len(part["facts"])
                            items.append(dict(category="instrumented_observation",observation=part))
                        else:
                            claim=_claim(self.reader.r,ref,e,set(verified),cited=cited);items.append(claim);all_claims.append(claim)
                    except (Rejected,ValueError,KeyError,TypeError,AttributeError):
                        items.append(_held(ref,"local_source_unavailable"))
                sources.append(dict(source=m.source,segment=m.segment,status="admitted_carrier",carrier=c,items=items,omitted_records=omitted))
            _annotate(self.reader.r,all_claims)
            self.reader._context()
            require(self.reader._coordinate(j,frame["event"])==coord,"cwm_claim_source_advanced")
            body=dict(schema=SCHEMA,status="attributed_knowledge_view",sources=sources,max_records=max_records,max_bytes=max_bytes,
                      snapshot_digest=hashed(coord),authority=None,presented=False,dispatch_authorized=False)
            public_data(body);out=dict(body,digest=hashed(body));require(len(canonical(out).encode())<=max_bytes,"cwm_claim_byte_budget")
            return out
    def read(self,*,max_records=24,max_bytes=12288):
        try:return self._read(max_records,max_bytes)
        except (Rejected,ValueError,KeyError,TypeError,AttributeError):return _no("local_claim_unavailable")
    def validate(self,p):
        try:
            require(p["schema"]==SCHEMA and p["status"]=="attributed_knowledge_view","cwm_claim_packet")
            fresh=self._read(p["max_records"],p["max_bytes"])
            require(fresh==p,"cwm_claim_packet_changed");return fresh
        except (Rejected,ValueError,KeyError,TypeError,AttributeError):return _no("local_claim_unavailable")
