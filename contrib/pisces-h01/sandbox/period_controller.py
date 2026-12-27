"""Fixed non-root side of a v2 grant. Only restore and inspection mount the vault."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
import socket
import sys

from pisces_h01 import budget, native_model
from pisces_h01.codec import Fault, Rejected, canonical, fields, hashed, millis, parse, require
from pisces_h01.config import Control
from pisces_h01.continuity.cognitiond import Cognition, shadow
from pisces_h01.continuity.gateway import Gateway
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Controls, Grant, MIXED
from . import archive_policy, continuity_vault as cv, managed_slots, period_grant, vault
from .native import Native
from .period_channel import Port, Remote

DATA=Path("/checkpoints")


def posts(view):
    """Only a confirmed notice on the current epoch counts as a successful send."""
    states = {x.data["id"]: x.data["state"] for c in ("part","reply")
              for x in view.items(c).values() if x.data["grant"]==view.grant and
              x.data["state"] in ("sent","simulated")}
    return hashed(states)


def audit(home, mode, info):
    """The copy is throwaway. Never open an original checkpoint for write."""
    guard=info["guard"]
    personal=info["personal"]
    require(type(personal) is bool and DATA.is_mount() and
            home.name=="h01-"+guard["instance"],"vault_boundary")
    extended=info["capacity"]==archive_policy.EXTENDED
    wide=info["wide"]
    require(type(wide) is bool and (not wide or extended and personal),"image_scope")
    limit=vault._capacity(personal,extended)
    require(info["capacity"]==limit,"wrong_capacity")
    if mode=="recover":
        from . import period_recovery
        return period_recovery.copied(home,DATA,info)
    count=vault.generation(DATA,limit)
    require(count==info["generation"] and count,"vault_generation")
    if mode=="save":
        c=Control(home/"private")
        require(c.identity.name==("pisces" if personal else "testfish"),"identity_role")
        cv.check_guard(c,guard,replay(c))
        vault.save(home,DATA,personal=personal,extended=extended,wide=wide)
        return {"generation":count+1}
    if mode=="restore":
        require(guard["profile"]==native_model.SIMULATED or
                (personal and guard["profile"]==period_grant.LIVE),"identity_profile")
        root=vault.restore(home,DATA,False,personal=personal,extended=extended,wide=wide)
        c=Control(home/"private")
        view=replay(c)
        require(view.checksum()==info["state"] and root==info["root"]
                and cv.anchor(c)==info["prefix"],"changed_checkpoint")
        return dict(root=root,epoch=view.epoch)
    require(mode in ("audit","diagnose") and not any(home.iterdir()),"preflight")
    files,size=vault._copy(DATA/f"v{count}",home,personal=personal,wide=wide)
    c=Control(home/"private")
    require(c.identity.name==("pisces" if personal else "testfish"),"identity_role")
    if mode=="diagnose":
        from pisces_h01.continuity.diagnostics import describe
        require(os.statvfs(DATA).f_flag & os.ST_RDONLY,"readonly_image")
        view=replay(c)
        cv.check_guard(c,guard,view)
        require(c.root==info["root"] and view.checksum()==info["state"] and view.epoch==info["epoch"],
                "diagnostic_replay")
        return describe(view,info["operation"],info["selector"])
    result=cv.inspect(c,guard,count)
    view=replay(c)
    if personal:
        from . import compat_history,night_review
        usage=c.identity/"usage/llm.jsonl"
        result["usage_anchor"]=compat_history.anchor(night_review.checked_file(usage,
                                                 archive_policy.IMAGE_BYTES if wide else vault.MAX_BYTES)
                                                      if os.path.lexists(usage) else b"")
    conv=view.get("dependency","paired.conversation")
    result.update(bytes=size,files=files,shadow=shadow(c,now=millis()),
                  conversation_version=conv.version if conv else 0,confirmed_hash=posts(view),
                  last_grant=view.grant,proofs=[hashed(v.data["receipt"])
                     for v in view.items("unit").values() if v.data["grant"]==view.grant])
    if personal:
        from .period_review import incident
        from . import period_queue,period_crossed,period_terminal,period_resume
        terminal=period_terminal.finding(view,result) or period_resume.finding(view,result)
        if terminal:
            result["terminal_review"]=terminal
        crossing=period_crossed.finding(view,result)
        if crossing:
            result["crossed_review"]=crossing
        queue=period_queue.finding(view,result)
        if queue:
            result["queue_review"]=queue
        finding=incident(view,result)
        if finding:
            result["fault_review"]=finding
    return result


def renew_shelf(c, reads):
    """Preserve the operator's book and issue a fresh, bounded public-read scope."""
    from pisces_h01 import library
    from pisces_h01.runtime import session
    with session(c) as r:
        r.drain()
        prior=r.db.execute("SELECT id FROM events WHERE kind='library.offered' "
                           "ORDER BY seq DESC LIMIT 1").fetchone()
        require(prior,"shelf_missing")
        meta=r.store.adapter.original(r.db,prior["id"])["payload"]
        book=dict(sha256=meta["draft"]["sha256"],card=meta["book"]) if "book" in meta else None
        library.offer(r,None,[],meta["edition"]+1,book=book,public_reads=reads)


async def run(home, file, channels, *, restore_profile=None):
    """A single authenticated socket inherited before starting any model or Bash."""
    require(not DATA.exists() and file not in channels and file>=3,"no_vault_in_worker")
    port=await Port.connect(socket.socket(fileno=file))
    try:
        frame=fields(await asyncio.wait_for(port.read(),15),("op","admission","guard","grant","started"))
        require(frame["op"]=="launch","grant_missing")
        grant=Grant.load(frame["grant"])
        guard=frame["guard"]
        admission=frame["admission"]
        personal=admission["personal"]
        real=grant.purpose=="private"
        require(grant.mode=="active" and type(personal) is bool and personal==grant.paired_dm
                and not grant.steering and not grant.auxiliary
                and (real or not grant.web_reads)
                and (not real or (personal and grant.policy_version in ("compat.2",MIXED)))
                and (len(grant.profiles)==1 or grant.policy_version==MIXED) and home.name=="h01-"+guard["instance"]
                and grant.primary=="codex" and len(channels)==grant.calls
                and grant.profiles[0].mode=="codex_ephemeral"
                and guard["profile"]==grant.profiles[0].model==
                    (period_grant.LIVE if real else native_model.SIMULATED)
                and grant.profiles[0].domains==(period_grant.PRIVATE if real else ("synthetic",)),
                "authority_scope")
        if grant.scheduling.image_cognition:
            require(grant.managed_image and (not real or admission.get("pair_digest")),
                    "image_cognition_authority")
        c=Control(home/"private")
        v=replay(c)
        require(c.root==admission["root"] and cv.anchor(c)==admission["prefix"] and
                v.checksum()==admission["continuity_digest"] and v.epoch==admission["epoch"]
                and not v.get("grant",grant.id),
                "not_quiescent")
        cv.check_guard(c,guard,v)
        from . import period_resume
        isolated=period_resume.stage(v,admission,grant)
        with Native(home,resume=True,personal=personal) as n:
            require(n.root==c.root and n.id==c.identity,"identity")
            n.managed_slots=managed_slots.Controller(home,channels)
            try:
                control=Controls(grant)
                backend=Remote(port,grant.profiles[0])
                providers={"codex":backend}
                if grant.policy_version==MIXED:
                    from .period_flash import Link
                    providers["deepseek"]=Link(backend,grant.backends["deepseek"])
                if grant.policy_version in ("compat.2",MIXED):
                    from pisces_h01.continuity.providers.compat import Ephemeral
                    backend.version=Ephemeral.version
                journal=Journal(c)
                with journal.owner(guard["instance"],grant.id,domain=grant.purpose,
                                   policy={"fingerprint":grant.fingerprint}):
                    period_resume.record(journal,isolated)
                    async with Gateway(journal,control,providers,
                                       mirror=backend.reserve,workspace=True,
                                       common_attention=grant.scheduling.common_projection) as g:
                        backend.gate=g
                        if "pair_digest" in admission:
                            from pisces_h01.continuity.journal import digest
                            require(real and grant.paired_dm and grant.policy_version==MIXED,
                                    "feedback_pairing")
                            g.compiler.pair_digest=digest(admission["pair_digest"])
                        if "source_catalogue" in admission:
                            from .originals import catalogue
                            from pisces_h01.continuity.policy import private_sources_allowed
                            require(private_sources_allowed(grant)
                                    and (not real or admission.get("pair_digest")), "source_scope")
                            g.compiler.source_catalogue=catalogue(admission["source_catalogue"])
                        if "previous_feedback" in admission:
                            prev,ids=admission["previous_feedback"]
                            require(real and grant.paired_dm and grant.terra_spent is not None
                                    and grant.policy_version==MIXED and prev==v.grant
                                    and journal.epoch==v.epoch+1 and 0<len(ids)<=grant.calls*grant.reply_parts,
                                    "previous_feedback_grant")
                            g.previous_feedback=(prev,tuple(ids))
                        backend.listener=asyncio.create_task(backend.listen())
                        async def progress(status):
                            await port.send("status",**status)
                        async with Host(g,n) as h:
                            dm=None
                            if grant.paired_dm:
                                from .period_mail import Client
                                from pisces_h01.continuity.direct import Paired
                                backend.mail=Client(backend)
                                dm=Paired(h,None,frame["started"],link=backend.mail,real=real)
                                dm.unanswered=admission.get("unanswered")
                                require(not grant.event_dm or (not dm.unanswered and
                                        (not real or g.compiler.pair_digest)), "event_dm_scope")
                                check=admission.get("crossed_review") or admission.get("terminal_review")
                                if dm.unanswered and check:
                                    require(real and grant.managed_image and check["grant"]==v.grant
                                            and check["epoch"]==v.epoch==journal.epoch-1
                                            and check["incoming"]==dm.unanswered
                                            and check["state"]==admission["continuity_digest"],
                                            "crossing_binding")
                                    dm.crossed=check
                                # Resolve the original inbox frontier before offering initiative.
                                try:
                                    await dm.poll()
                                except (Fault,Rejected):
                                    # The collector handles outages. No send or read until a good poll.
                                    dm.error="first_poll"
                                # One immutable edition per snapshot even if public reads are disabled.
                                await asyncio.to_thread(renew_shelf,c,grant.web_reads)
                                if grant.web_reads:
                                    from pisces_h01.continuity.public import ReadLease
                                    h.broker.public=ReadLease(g,backend.mail,paired=dm)
                                    g.compiler.horizon.public=h.broker.public
                            from .period_status import project
                            async def display(stretch,index):
                                await project(port,grant.id,journal.epoch,n,stretch,index)
                            if restore_profile is not None:
                                from pisces_h01.continuity.personal_runtime import ApprovedLabels, start
                                require(real and grant.research_inbox and callable(restore_profile),
                                        "archive_private_host")
                                try:
                                    labels = await asyncio.to_thread(restore_profile, g)
                                    if labels is not None:
                                        require(type(labels) is ApprovedLabels, "archive_label_scope")
                                        await asyncio.to_thread(start, g, labels.profile, labels=labels)
                                except (OSError, Fault, Rejected):
                                    journal.emit("workspace.proposed", facts={"source": "personal_migration",
                                                                             "state": "unavailable"})
                            owner=Cognition(h,direct=dm,notify=progress,displayed=display)
                            if real:
                                delay=max(0,admission["after"]-control.now()/1000)
                                owner.until_rest=owner.next_open=control.monotonic()+delay
                            summary=await owner.run()
                    require(not n.running and budget.snapshot(c.directory)["paused"],"still_running")
                    cv.checkpoint(journal,guard,admission["generation"]+1,grant.policy_version,
                                  list(grant.profiles[0].domains),allowed=tuple(providers))
                    signature=journal.checksum()
                    units=list(g.ledger.current().values())
                    report=g.ledger.report()
                require(replay(c).checksum()==signature and
                        budget.snapshot(c.directory)["calls_used"]==len(units),"replay_mismatch")
                await port.send("closed",grant=grant.id,epoch=journal.epoch,digest=signature,
                     root=c.root,summary=summary,report=report,channels=len(channels),confirmed_hash=posts(journal),actions=sum(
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
