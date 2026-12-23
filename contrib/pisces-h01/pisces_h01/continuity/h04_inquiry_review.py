"""Source-only review candidate, no action/task mutation or new store.

Installed beside V4.4 continuity/cwm_attributed_knowledge.py. Only exact
currently admitted same-atom opposite reports are paired. Exclusive atoms
need an explicit native scoped edge witness, absent from V4.4 packet.
Do not infer a missing source or truth from a held report. This is not
a scheduling API: persistent stock owner dedup/admission remains OFF.
"""
from ..codec import Rejected,canonical,hashed,require
from .cwm_attributed_knowledge import NativeAttributedRead

SCHEMA="pisces.h04.native-inquiry-review/1"
CATEGORIES={"external_report","document_claim"}

def _no():
    return dict(schema=SCHEMA,status="unavailable",obligations=[],
                presented=False,admission_enabled=False,authority=None,
                dispatch_authorized=False)

def read_review(reader,packet,*,budget=4096):
    """Read only previously selected native CWM sources in same invocation.

    issue_key is stable within the actual owner/thread/atom. evidence_key
    changes only with a changed admitted conflict witness set; no clock,
    unknown, or current cursor alone reopens a review. These are proposed
    keys, not new native task IDs. No consumer may act without separately
    checked existing H03 intention history/owner admission.
    """
    try:
        require(type(reader)is NativeAttributedRead,"h04_inquiry_reader")
        require(type(budget)is int and 512<=budget<=16384,"h04_inquiry_budget")
        current=reader.validate(packet)
        require(current==packet and packet["status"]=="attributed_knowledge_view" and
                packet["authority"]is None and not packet["presented"] and
                not packet["dispatch_authorized"],"h04_inquiry_current")
        native=reader.reader
        j,g,profile=native._context()
        require(j._owner and j._owner[1]==j.grant==g.grant.id and
                j._domain==g.grant.purpose=="synthetic","h04_inquiry_owner")
        groups={}
        for source in current["sources"]:
            if source["status"]!="admitted_carrier":continue
            for item in source.get("items",()):
                if (item.get("status")!="active_attributed" or
                    item.get("category")not in CATEGORIES or
                    item.get("native_assessment")!="conflicting_attributed_reports" or
                    item.get("truth_verified")is not False):continue
                require(item["source_ref"]==item["evidence_ref"] and
                        item["polarity"]in("positive","negative"),"h04_inquiry_exact_ref")
                key=item["atom_ref"]
                group=groups.setdefault(key,{})
                ref=item["source_ref"]
                require(ref not in group or group[ref]==item,"h04_inquiry_duplicate")
                group[ref]=item
        out=[]
        for atom,items in sorted(groups.items()):
            rows=[items[k]for k in sorted(items)]
            polarity={x["polarity"]for x in rows}
            if polarity!={"positive","negative"}:continue
            # Exact typed same-atom proposition, not a lexical claim match.
            require(all(x["proposition"]==rows[0]["proposition"]for x in rows),
                    "h04_inquiry_same_atom")
            evidence=[dict(ref=x["source_ref"],digest=x["source_digest"],
                           polarity=x["polarity"])for x in rows]
            issue_key=hashed(dict(owner=j.control.root,thread=native.inv.thread,
                                  scope=j._domain,atom=atom,
                                  reason="contradictory_attributed_reports"))
            evidence_key=hashed(evidence)
            out.append(dict(issue_key=issue_key,evidence_key=evidence_key,
                            reason="contradictory_attributed_reports",
                            atom_ref=atom,sources=evidence,
                            truth_verified=False,action_authority=None,
                            allowed_next="owner_review_only"))
        # Re-read exact native current source before return. No held or
        # absent source is promoted to a reason to contact anyone.
        require(reader.validate(packet)==current,"h04_inquiry_source_changed")
        body=dict(schema=SCHEMA,status="review_readout",obligations=out,
                  source_packet_digest=current["digest"],
                  complete=False,presented=False,admission_enabled=False,
                  authority=None,dispatch_authorized=False)
        result=dict(body,digest=hashed(body))
        require(len(canonical(result).encode())<=budget,"h04_inquiry_budget")
        return result
    except (Rejected,ValueError,KeyError,TypeError,AttributeError):
        return _no()
