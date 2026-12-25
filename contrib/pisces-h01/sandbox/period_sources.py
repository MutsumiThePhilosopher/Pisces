"""Revalidate selected Owl references in the controller that owns the journal.

The provider host never gets a journal, files, proxy capabilities, or a
decision supplied by the model. Only the current request can ask the
controller whether versions in its existing transcript are still current.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

from pisces_h01 import meter
from pisces_h01.codec import Rejected,fields,hashed,require,unique_ids
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.providers.deep_history import world_bindings,world_live
from pisces_h01.continuity.threads import image_recall_live,note_actions_live


def references(segment):
    if segment is None:
        return None
    return dict(domains=list(segment.domains),sources=dict(segment.recall_sources),
                claims=dict(segment.recall_claims),world=dict(segment.world_sources),
                **({"note_actions":sorted(segment.note_actions)} if getattr(segment,"note_actions",()) else {}),
                **({"intentions":dict(segment.recall_intentions)} if getattr(segment,"recall_intentions",{}) else {}))


def binding(e):
    return {k:e[k] for k in ("request","epoch","grant","session","manifest_hash")}


def validate(activity,previous):
    gate=activity.gate
    current=world_bindings(activity.packet.manifest)
    with gate.j._mutex:
        require(gate.grant.managed_image and gate.active is activity,"image_current")
        try:
            activity.sending()
        except Rejected:
            return False,False,False
        if not world_live(gate,current,activity.e):
            return False,False,False
        if previous is None:
            return True,True,True
        fields(previous,("domains","sources","claims","world"),("intentions","note_actions"))
        require(activity.e["provider"]=="deepseek" and
                set(previous["domains"])<=set(activity.profile.domains),"image_domains")
        actions=unique_ids(previous.get("note_actions",[]),meter.PROTOCOL_ROWS)
        scoped=all((row:=gate.j.get("action",ident)) and row.data["thread"]==activity.e["thread"]
                   and (row.data["epoch"],row.data["grant"])==(gate.j.epoch,gate.j.grant)
                   and set(row.domains)<=set(previous["domains"]) for ident in actions)
        pending=gate.inbox.deps.pending
        return (True,scoped and note_actions_live(gate.j,actions,pending)
                and image_recall_live(gate.j,previous["domains"],previous["sources"],previous["claims"],
                                      previous.get("intentions",{}),pending=pending),
                world_live(gate,previous["world"],activity.e,retained=True))


async def respond(remote,packet,activity,row):
    fields(row,("op","challenge","scope","previous","request","epoch","grant"))
    require(remote.active is activity and activity.packet is packet and
            row["scope"]==binding(packet.envelope),"image_request")
    answers=await asyncio.to_thread(validate,activity,row["previous"])
    await remote.io.send("sources.checked",challenge=row["challenge"],proof=hashed(row),
                         results=list(answers),**{k:row[k] for k in ("request","grant","epoch")})


@dataclass
class Witness:
    old: dict | None
    recalls: bool
    world: bool

    def matches(self,segment):
        return (not segment.messages or self.recalls and self.world and references(segment)==self.old)


async def query(item,segment):
    """Never transmit previous provider content, only earlier signed source references."""
    gate=item.gate
    require(gate.active is item and not item.presented and not item.stopped
            and gate.grant.managed_image and not item.source_query,"image_request")
    row=dict(op="sources.check",challenge=uuid4(),scope=binding(item.e),
             previous=references(segment),**item.binding)
    future=asyncio.get_running_loop().create_future()
    item.source_query=(row,future)
    try:
        await gate.port.send(**row)
        current,recall,world=await asyncio.wait_for(future,15)
        if not current:
            item.invalidate_sources()
        return Witness(row["previous"],recall,world)
    finally:
        item.source_query=None


def receive(item,row):
    require(item and item.source_query and not item.presented,"image_request")
    question,future=item.source_query
    fields(row,("op","challenge","proof","results","grant","epoch","request"))
    require(not future.done() and row["challenge"]==question["challenge"]
            and row["proof"]==hashed(question) and all(row[k]==v for k,v in item.binding.items())
            and type(row["results"]) is list and len(row["results"])==3
            and all(type(v) is bool for v in row["results"]),"image_proof")
    future.set_result(row["results"])
