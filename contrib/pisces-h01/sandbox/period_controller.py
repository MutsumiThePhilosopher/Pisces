"""Fixed non-root side of a v2 grant. Only restore and inspection mount the vault."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
import socket
import sys

from pisces_h01 import budget, native_model
from pisces_h01.codec import canonical, fields, hashed, millis, parse, require
from pisces_h01.config import Control
from pisces_h01.continuity.cognitiond import Cognition, shadow
from pisces_h01.continuity.gateway import Gateway
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Controls, Grant
from . import continuity_vault as cv, managed_slots, vault
from .native import Native
from .period_channel import Port, Remote

DATA=Path("/checkpoints")


def audit(home, mode, info):
    """The copy is throwaway. Never open an original checkpoint for write."""
    guard=info["guard"]
    personal=info["personal"]
    require(type(personal) is bool and DATA.is_mount() and
            home.name=="h01-"+guard["instance"],"vault_boundary")
    count=vault.generation(DATA,vault.WAKE_CHECKPOINTS if personal else vault.MAX_CHECKPOINTS)
    require(count==info["generation"] and count,"vault_generation")
    if mode=="restore":
        require(not personal and guard["profile"]==native_model.SIMULATED,"offline_identity")
        root=vault.restore(home,DATA,False)
        c=Control(home/"private")
        view=replay(c)
        require(view.checksum()==info["state"] and root==info["root"]
                and cv.anchor(c)==info["prefix"],"changed_checkpoint")
        return dict(root=root,epoch=view.epoch)
    require(mode=="audit" and not any(home.iterdir()),"preflight")
    files,size=vault._copy(DATA/f"v{count}",home,personal=personal)
    c=Control(home/"private")
    require(c.identity.name==("pisces" if personal else "testfish"),"identity_role")
    result=cv.inspect(c,guard,count)
    view=replay(c)
    result.update(bytes=size,files=files,shadow=shadow(c,now=millis()),
                  last_grant=view.grant,proofs=[hashed(v.data["receipt"])
                     for v in view.items("unit").values() if v.data["grant"]==view.grant])
    return result


async def run(home, file, channels):
    """A single authenticated socket inherited before starting any model or Bash."""
    require(not DATA.exists() and file not in channels and file>=3,"no_vault_in_worker")
    port=await Port.connect(socket.socket(fileno=file))
    try:
        frame=fields(await asyncio.wait_for(port.read(),15),("op","admission","guard","grant"))
        require(frame["op"]=="launch","grant_missing")
        grant=Grant.load(frame["grant"])
        guard=frame["guard"]
        admission=frame["admission"]
        require(grant.mode=="active" and grant.purpose=="synthetic" and not grant.paired_dm
                and not grant.steering and not grant.auxiliary and not grant.web_reads
                and len(grant.profiles)==1 and home.name=="h01-"+guard["instance"]
                and grant.primary=="codex" and len(channels)==grant.calls
                and grant.profiles[0].mode=="codex_ephemeral"
                and guard["profile"]==grant.profiles[0].model==native_model.SIMULATED,
                "authority_scope")
        c=Control(home/"private")
        v=replay(c)
        require(c.root==admission["root"] and cv.anchor(c)==admission["prefix"] and
                v.checksum()==admission["continuity_digest"] and v.epoch==admission["epoch"]
                and not any(cv.unsettled(v).values()) and not v.get("grant",grant.id),
                "not_quiescent")
        cv.check_guard(c,guard,v)
        with Native(home,resume=True) as n:
            require(n.root==c.root and n.id==c.identity,"identity")
            n.managed_slots=managed_slots.Controller(home,channels)
            try:
                control=Controls(grant)
                backend=Remote(port,grant.profiles[0])
                if grant.policy_version=="compat.2":
                    from pisces_h01.continuity.providers.compat import Ephemeral
                    backend.version=Ephemeral.version
                journal=Journal(c)
                with journal.owner(guard["instance"],grant.id,domain="synthetic",
                                   policy={"fingerprint":grant.fingerprint}):
                    async with Gateway(journal,control,{"codex":backend},
                                       mirror=backend.reserve,workspace=True) as g:
                        backend.gate=g
                        backend.listener=asyncio.create_task(backend.listen())
                        async def progress(status):
                            await port.send("status",**status)
                        async with Host(g,n) as h:
                            summary=await Cognition(h,notify=progress).run()
                    require(not n.running and budget.snapshot(c.directory)["paused"],"still_running")
                    cv.checkpoint(journal,guard,admission["generation"]+1,grant.policy_version,
                                  ["synthetic"])
                    signature=journal.checksum()
                    units=list(g.ledger.current().values())
                    report=g.ledger.report()
                require(replay(c).checksum()==signature and
                        budget.snapshot(c.directory)["calls_used"]==len(units),"replay_mismatch")
                await port.send("closed",grant=grant.id,epoch=journal.epoch,digest=signature,
                     root=c.root,summary=summary,report=report,actions=sum(
                        1 for x in journal.items("action").values()
                        if x.data.get("grant")==grant.id and x.data["state"]=="finished"),
                     proof=[hashed(x.data["receipt"]) for x in units])
            finally:
                n.managed_slots.close()
    finally:
        await port.close()


def entry(args):
    home=Path(os.environ["HOME"])
    require(os.geteuid() and Path.cwd()==home and home.parent==Path("/tmp") and
            home.name.startswith("h01-") and socket.gethostname()=="sealed-lab" and
            {n for i,n in socket.if_nameindex()}<={"lo"},"controller")
    mode,*rest=args
    if mode=="compute":
        fd,*channels=map(int,rest)
        asyncio.run(run(home,fd,channels))
    else:
        require(not rest,"controller_arguments")
        print(canonical(audit(home,mode,parse(sys.stdin.buffer.read(32769),32768))))
    return 0
