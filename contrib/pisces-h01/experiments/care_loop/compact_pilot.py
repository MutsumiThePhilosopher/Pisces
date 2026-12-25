"""Optional host compact-proof attention selector in the isolated pilot.

No truncation, no elevated scope. Candidate proof map stays in trusted host
memory; actual C04 receives original full refs from the current Concern.
This synchronous research adapter is not a native production fence.
"""
from hashlib import sha256
import json
from .concerns import nominations
from .compact_proof import compact_select,public_cards,resolve_selected
from .pilot import pulse

def compact_pulse(opportunity,affordances,concern_events,action_events,authority,fixture,
                  *,now,other_candidates=(),wait_age=None,lane_age=None,slots=1):
    scope=(authority.scope,)
    generation="generation-"+sha256(json.dumps([now,scope,sorted(authority.refs)]).encode()).hexdigest()
    def chooser(concerns,*,allowed_refs,other_candidates,wait_age,lane_age,slots,bytes_budget):
        allowed=frozenset(allowed_refs)&authority.refs
        authority_map={scope:allowed}
        full=tuple([*other_candidates,*nominations(concerns,allowed_refs=allowed)])
        result=compact_select(full,allowed_by_scope=authority_map,generation=generation,
                  wait_age=wait_age,lane_age=lane_age,slots=slots,bytes_budget=bytes_budget)
        board=result.board
        current={card["id"]:card for card in
                 [*other_candidates,*nominations(concerns,allowed_refs=allowed)]}
        rejected=set()
        for compact in public_cards(result):
            orig=current.get(compact["id"])
            if orig is None:
                rejected.add(compact["id"]);continue
            proof=resolve_selected(result,compact,current_scope=tuple(orig["scope"]),
                         allowed_by_scope=authority_map,current_generation=generation,
                         current_card=orig)
            if proof.state!="selected":
                rejected.add(compact["id"])
        if rejected:
            for ident in rejected:board["decisions"][ident]="ineligible"
            board["broadcasts"]=[{**group,"cards":[c for c in group["cards"] if c["id"] not in rejected]}
                                 for group in board["broadcasts"]]
        return board
    return pulse(opportunity,affordances,concern_events,action_events,authority,fixture,
                 now=now,other_candidates=other_candidates,wait_age=wait_age,
                 lane_age=lane_age,slots=slots,board_selector=chooser)
