"""Candidate-only signed operator probe-deck inquiry binding.
No action, rank, memory or authority. Only synthetic existing H02 probe owner.
The target is a declared question, NOT a verified fact or completed objective.
"""
from ..codec import canonical,hashed,key,require,Rejected,uid
from .. import probes
from .journal import parents
from .grounded_motivation import probe_identity
import json

SCHEMA="pisces.continuity.probe-inquiries/1"
OBJECTIVE="current_measurement_question"
TERMINAL="independent_native_binary_observation"
MAX=8


def cited_criteria(owner, basis, forecasts):
    """Private analogue of a declared question, from a signed precommitment.

    Do not import a synthetic deck, guess a probability, or grant a probe.
    A measurement that never arrives is unknown.
    """
    require(owner.basis(basis.thread) == basis, "inquiry_stale_work")
    g = owner.g
    questions = []
    for item in forecasts:
        end = item["deadline"]
        if not (item["id"] in basis.refs and item["status"] == "pending"
                and g.j.clock() < end <= g.grant.until_ms):
            continue
        try:
            target = _target(json.loads(item["target"]))
        except Rejected:
            continue
        questions.append(dict(prediction=item["id"], target=target, objective=OBJECTIVE,
                              terminal=TERMINAL, expires_at=end, missing="unknown"))
        if len(questions) == MAX:
            break
    return questions

def _owner(loop):
    g=loop.g;j=loop.j
    require(j._domain=="synthetic" and j._owner and g.j is j and
            g.controls.grant is g.grant and j._owner[1:]==(j.grant,j.epoch) and
            g.cfg.h02_dynamics and g.grant.purpose=="synthetic" and g.grant.id==j.grant,
            "inquiry_owner_scope")
    g.controls.check("monolith")
    return j,g

def _target(t):
    require(type(t)is dict and len(canonical(t).encode())<=1024,"inquiry_target_size")
    m=probes.target(t)
    # First version only the native R57 implemented field comparison.
    # Extension needs actual terminal-evidence support, not prose.
    require(m=="file/v1" and t["test"]=="field","inquiry_target_not_supported")
    return json.loads(canonical(t))

def _work(j,p):
    t=j.get("thread",p["thread"]);w=j.get("workset",p["thread"])
    require(t and w and set(t.domains+w.domains)=={"synthetic"} and
            t.data["workset"]==w.ref and t.data["state"]!="archived" and
            not t.data["waiting"] and not j.get("followup",p["thread"]) and
            not j.get("migration",p["thread"]),"inquiry_current_work")
    require(w.ref in p["refs"],"inquiry_probe_work_ref")
    return t,w

def bind_criteria(loop,ps,criteria):
    """Called in stock operator register_probes, after ordinary validation.
    No arbitrary source IDs: exact native probe and current signed workset.
    Replacement of existing deck or ordinary legacy registration withdraws
    optional binding. No new event family or second registry.
    """
    j,g=_owner(loop)
    require(type(criteria) in (list,tuple) and 0<len(criteria)<=MAX,"inquiry_count")
    fence=g.controls.fence('monolith');epoch,grant=j.epoch,j.grant
    byid={p["id"]:p for p in ps}
    require(len(byid)==len(ps),"inquiry_probe_duplicate")
    rows=[];seen=set()
    for c in criteria:
        require(type(c)is dict and set(c)=={"probe","target","objective","terminal","expires_at"} and
                c["objective"]==OBJECTIVE and c["terminal"]==TERMINAL,"inquiry_shape")
        pid=uid(c["probe"]);p=byid.get(pid)
        require(p and pid not in seen and p["scope"]=="synthetic","inquiry_probe")
        seen.add(pid);_,w=_work(j,p);target=_target(c["target"])
        expiry=c["expires_at"]
        require(type(expiry)is int and j.clock()<expiry<=g.grant.until_ms,"inquiry_window")
        require(all(ref in j.events and set(j.events[ref]["domains"])=={"synthetic"} for ref in p["refs"]),
                "inquiry_source_scope")
        rows.append(dict(probe=pid,target=target,objective=OBJECTIVE,terminal=TERMINAL,
                         expires_at=expiry,workset_ref=w.ref,thread=p["thread"],
                         criterion_id=hashed([target,OBJECTIVE,TERMINAL])))
    _owner(loop)
    g.controls.check("monolith",fence=fence)
    require((epoch,grant)==(j.epoch,j.grant),"inquiry_owner_advanced")
    return dict(schema=SCHEMA,identity=j.control.root,grant=grant,epoch=epoch,
                rows=sorted(rows,key=lambda x:x["probe"]))

def read_binding(loop,proposal,*,expected_target):
    """Current existing probe proposal only. Revalidate exact stock producer
    eligibility and signed deck delta. No arbitrary old deck/record lookup.
    Current criterion declaration does not establish any terminal evidence.
    """
    try:
        j,g=_owner(loop)
        with j._mutex:
            _owner(loop);fence=g.controls.fence('monolith');epoch,grant=j.epoch,j.grant
            require(proposal.kind=="probe" and proposal.scope=="synthetic","inquiry_proposal")
            k=key("image-probe-deck",j.control.root);deck=j.get("cursor",k)
            require(deck and set(deck.domains)=={"synthetic"} and deck.ref in proposal.refs,"inquiry_deck")
            body=deck.data.get("inquiries")
            require(body and body["schema"]==SCHEMA and body["identity"]==j.control.root and
                    body["epoch"]==j.epoch and body["grant"]==j.grant,"inquiry_owner_version")
            event=j.events.get(deck.ref);detail=j.detail(deck.ref)
            require(event and event["mode"]=="actual" and event["branch"]==j.control.root and
                    event["grant"]==j.grant and event["epoch"]==j.epoch and
                    event["kind"]=="workspace.proposed" and set(event["domains"])=={"synthetic"} and
                    detail["facts"]==dict(cognition_image=True,source="operator",kind="hypotheses"),
                    "inquiry_signed_deck")
            require(set(deck.data["refs"])==set(parents(event,detail)) and len(detail["changes"])==1 and
                    detail["changes"][0]["collection"]=="cursor" and detail["changes"][0]["id"]==k and
                    detail["changes"][0]["data"]==deck.data,"inquiry_exact_signed_delta")
            candidates=[p for p in deck.data["probes"] if p["thread"]==proposal.thread]
            for p in candidates:
                t,w=_work(j,p)
                im=w.data["material"].get("impression",{})
                work_refs=tuple(dict.fromkeys((w.ref,*im.get("supports",()),*im.get("challenges",()))))
                if probe_identity(p,deck.data["hypotheses"],work_refs)!=proposal.id:continue
                matching=[x for x in body["rows"]if x["probe"]==p["id"]]
                require(len(matching)==1,"inquiry_not_bound")
                c=matching[0]
                require(c["thread"]==proposal.thread and c["workset_ref"]==w.ref and
                        c["objective"]==OBJECTIVE and c["terminal"]==TERMINAL and
                        c["target"]==_target(expected_target) and c["criterion_id"]==hashed([c["target"],OBJECTIVE,TERMINAL]) and
                        j.clock()<c["expires_at"]<=g.grant.until_ms,"inquiry_stale_or_wrong_target")
                allowed=set(g.grant.backends[g.grant.primary].domains)
                # Native H02 proposal generator rechecks exact source refs,
                # hypotheses, gain, budget and applicability. No new policy.
                require(proposal in loop.h02_probes(t,w,allowed),"inquiry_not_current_probe")
                _owner(loop);g.controls.check("monolith",fence=fence)
                require((epoch,grant)==(j.epoch,j.grant) and j.get("cursor",k).ref==deck.ref and
                        j.get("workset",proposal.thread).ref==w.ref,"inquiry_owner_advanced")
                return dict(status="declared_inquiry_only",criterion=json.loads(canonical(c)),deck_ref=deck.ref,
                       proposal_id=proposal.id,scope="synthetic",epoch=j.epoch,grant=j.grant,
                       authority=None,terminal_evidence="UNKNOWN",rank_modified=False)
            raise Rejected("inquiry_not_current_probe")
    except (Rejected,ValueError,KeyError,TypeError,AttributeError):
        return dict(status="unavailable",authority=None,terminal_evidence="UNKNOWN",rank_modified=False)
