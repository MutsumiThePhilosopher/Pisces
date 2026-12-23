"""Bounded multi-source native situation read, existing sole Workspace only.
Synthetic owner opt-in. No scheduler, authority, store, model or fact write.
Each mapping explicitly configured by trusted owner, never actor query JSON.
`observed_source` means its selected signed carrier was admitted for read;
it does NOT mean every fact is known or that the world model is complete.
`complete_carriers` means every configured mapping had an admitted carrier,
not comprehensive knowledge. Current/historical uncertainty is per fact.
"""
from dataclasses import dataclass
from ..codec import Rejected,canonical,hashed,require,name,uid,public_data
from . import common_workspace as common
from .cwm_read_service import NativeCWMRead
from .cwm_observed_knowledge import _accepted,_facts

SCHEMA="pisces.cwm.native-situation/1"

@dataclass(frozen=True)
class SituationSource:
    source:str
    segment:str
    domain:str
    thread:str
    def __post_init__(self):
        name(self.source);name(self.segment);uid(self.thread)
        # Only this existing native research scope has been validated.
        require(self.domain=="synthetic","cwm_situation_fixture_scope")

def _unknown(reason):return dict(schema=SCHEMA,status="unavailable",reason=reason,authority=None,
                                 presented=False,dispatch_authorized=False)

class NativeSituationRead:
    def __init__(self,board,runtime,controls,inv,binding,*,sources,slots=3,byte_cap=3200):
        require(type(sources)is tuple and 0<len(sources)<=4 and all(type(s)is SituationSource for s in sources),
                "cwm_situation_mappings")
        require(len({(s.source,s.segment)for s in sources})==len(sources),"cwm_situation_duplicate_mapping")
        self.sources=sources
        self.reader=NativeCWMRead(board,runtime,controls,inv,binding,observer_source=sources[0].source,slots=slots,byte_cap=byte_cap)
    def _read(self,max_facts,max_bytes):
        require(type(max_facts)is int and 1<=max_facts<=32 and type(max_bytes)is int and 512<=max_bytes<=16384,"cwm_situation_budget")
        j,g,profile=self.reader._context()
        require(j._owner and j._owner[1]==j.grant==g.grant.id and j._domain==g.grant.purpose=="synthetic","cwm_situation_owner")
        require(all(s.thread==self.reader.inv.thread and s.domain==j._domain and s.domain in profile.domains for s in self.sources),
                "cwm_situation_scope")
        with j._mutex:
            frame=common.frame(self.reader.board,self.reader.inv,profile,slots=self.reader.slots,byte_cap=self.reader.byte_cap)
            before=self.reader._coordinate(j,frame["event"])
            remaining=max_facts
            mappings={(s.source,s.segment):s for s in self.sources}
            results={k:dict(source=s.source,segment=s.segment,status="unavailable",reason="not_selected_or_not_authorized")
                     for k,s in mappings.items()}
            admitted=set()
            # Exactly existing elected/packed frame order, no second attention.
            for card,origin in zip(frame["cards"],frame["native_cards"],strict=True):
                row=j.get("workspace",origin["id"])
                if not row or row.data["content"]["kind"]!="common_observation":continue
                stream=j.get("stream",row.data["content"]["target"])
                rec=j.get("inbox",stream.data["id"])if stream else None
                if not rec:continue
                o=rec.data["observation"]
                k=(o["source"],o["segment"]);m=mappings.get(k)
                if m is None or k in admitted:continue
                if o["domain"]!=m.domain or o["threads"]!=[m.thread]:continue
                # Existing exact proof and configured domain/thread, before
                # any raw observation/evidence read. No learned label routing.
                try:
                    accepted=_accepted(j,profile,self.reader,card,origin,m.source)
                    require(accepted is not None,"cwm_situation_carrier")
                    local=remaining;parts=[]
                    for ref in accepted["refs"]:
                        part=_facts(self.reader.r,ref,local)
                        local-=len(part["facts"]);parts.append(part)
                    result=dict(source=m.source,segment=m.segment,status="observed_source",
                                carrier=accepted,observations=parts)
                    public_data(result)
                    # Reserve all configured unavailable records and future
                    # envelope fields before admitting a new source.
                    candidate=dict(results);candidate[k]=result
                    body=self._body(candidate,before,max_facts,max_bytes)
                    require(len(canonical(body).encode())<=max_bytes,"cwm_situation_byte_budget")
                except (Rejected,ValueError,KeyError,TypeError,AttributeError):
                    results[k]=dict(source=m.source,segment=m.segment,status="unavailable",reason="local_or_budget")
                    continue
                admitted.add(k)
                results[k]=result;remaining=local
            self.reader._context()
            require(self.reader._coordinate(j,frame["event"])==before,"cwm_situation_source_advanced")
            body=self._body(results,before,max_facts,max_bytes)
            require(len(canonical(body).encode())<=max_bytes,"cwm_situation_byte_budget")
            return body
    def _body(self,results,coord,max_facts,max_bytes):
        sources=[results[(s.source,s.segment)]for s in self.sources]
        out=dict(schema=SCHEMA,status="situation_view",sources=sources,
                 complete_carriers=all(s["status"]=="observed_source"for s in sources),
                 snapshot_digest=hashed(coord),max_facts=max_facts,max_bytes=max_bytes,
                 authority=None,presented=False,dispatch_authorized=False)
        return dict(out,digest=hashed(out))
    def read(self,*,max_facts=24,max_bytes=8192):
        try:return self._read(max_facts,max_bytes)
        except (Rejected,ValueError,KeyError,TypeError,AttributeError):return _unknown("local_situation_unavailable")
    def validate(self,packet):
        try:
            require(packet["schema"]==SCHEMA and packet["status"]=="situation_view","cwm_situation_packet")
            fresh=self._read(packet["max_facts"],packet["max_bytes"])
            require(fresh==packet,"cwm_situation_packet_changed")
            return fresh
        except (Rejected,ValueError,KeyError,TypeError,AttributeError):return _unknown("local_situation_unavailable")
