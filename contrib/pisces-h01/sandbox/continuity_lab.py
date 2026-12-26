"""Opt-in sealed controller. Fixed roles on inherited pipes only, no network, credentials or timers."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import time

from pisces_h01.codec import canonical, millis, one, require
from pisces_h01.config import Control
from pisces_h01.continuity.gateway import Gateway
from pisces_h01.continuity.journal import Journal, uuid4
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Controls, Grant
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.threads import Threads
from . import managed_slots, sealed
from .native import BASE, Native

PROGRAM=BASE/"deploy/continuity-lab"


def control(home,case,fds):
    args=sealed.controller(home,"model-pipe",fds)
    n=args.index(str(sealed.PROGRAM))
    args[n:]=["/repo/contrib/pisces-h01/deploy/continuity-lab","--controller",case,
              *[str(fd) for fd in fds]]
    return args


def outer(case,seconds,slots,*,pipe=False):
    """Parent launcher. Every bind and permission is fixed before the inner launch."""
    require(os.geteuid() or (os.getenv("INVOCATION_ID") and os.path.ismount("/tmp") and
            Path("/proc/thread-self/children").is_file()),"transient_unit_required")
    require(1<=slots<=180 and 60<=seconds<=10800,"trial_budget")
    until=time.monotonic()+seconds
    personal=case in ("b9-flash-dry", "b9-flash-paid")
    initialization="paired-model-pipe" if personal else "model-pipe"
    os.umask(0o022)
    with sealed.scratch(None) as (home,_), ExitStack() as stack:
        if not os.geteuid():
            os.chown(home,65534,65534)
        env=dict(sealed.BASE_ENV,HOME=str(home),TMPDIR="/tmp")
        create=subprocess.run(sealed.controller(home,initialization),env=env,stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE,timeout=30)
        require(not create.returncode and len(create.stdout)==37,"bootstrap")
        c=sealed.untrusted_mounts(home,create.stdout.decode().strip(),personal=personal)
        pool=managed_slots.Pool(stack,c,slots)
        proc=subprocess.Popen(control(home,case,pool.fds),env=env,pass_fds=pool.fds,
                              stdin=None if pipe else subprocess.DEVNULL)
        stack.callback(sealed.stop,proc)
        return pool.run(proc,until)


def command(case,seconds,slots,*,unit=None):
    argv=[str(PROGRAM),"--sealed",case,str(seconds),str(slots)]
    if os.geteuid():
        return argv
    lab=runpy.run_path(str(BASE/"deploy/sealed-lab"))
    lab["verify"]()
    pre=lab["unit"](max(130,seconds))[:-1]
    if unit is not None:
        pre[-1:-1]=["--unit="+unit,"-p","LimitNOFILE=4096"]
    return [*pre,*argv]


async def check(n,c):
    """Use a simulated HTTP response, really open a memory and publish under the native run."""
    import secrets
    import json
    sys.path.insert(0,str(BASE/"tests"))
    from deep_fixture import profile,HTTP,call,chat
    marker=secrets.token_hex(11)
    (n.work/"parcel").write_text(marker)
    tick=chr(96)*3
    def mock(history):
        if len(history)==1:
            require(marker not in canonical(history),"marker_leak")
            script=("test ! -e /run/credentials; test ! -e /lab/client/admin; "
                    "test ! -e "+str(c.directory)+"/control.json; "
                    "test ! -e /repo/bin/llm; cat parcel")
            return chat(tools=[call("sandbox_job",script)])
        if len(history)==2:
            feedback=[m for m in history[-1]["messages"] if m["role"]=="tool"]
            value=json.loads(feedback[0]["content"])["stdout"]
            require(value==marker,"feedback")
            return chat(tick+"bash\nprintf %s "+value+" > choice\ncat choice\n"+tick)
        require(len(history)==3 and marker in history[-1]["messages"][-1]["content"],"roundtrip")
        return chat(tick+"bash\nFINAL='sealed protocol'\n"+tick)
    link=HTTP(mock)
    bp=profile(calls=4)
    grant=Grant(uuid4(),millis()+115000,115000,4,"deepseek",(bp,),mode="active",receive=10000)
    journal=Journal(c)
    with journal.owner("lab",grant.id,domain="synthetic",policy=dict(fingerprint=grant.fingerprint)):
        thread=Threads(journal).open("Unresolved question")
        async with Gateway(journal,Controls(grant),{"deepseek":DeepSeek(bp,link)}) as g:
            async with Host(g,n) as host:
                run=await host.step(thread)
                states=[a.data["state"] for a in journal.items("action").values()]
                if run.code or run.finish!="local_final":
                    print(canonical(dict(finish=run.finish,errors=run.errors,code=run.code,
                          actions=[(x.data["state"],x.data.get("reason"))
                                   for x in journal.items("action").values()],
                          units=[(u.data["state"],u.data["receipt"]["reason"])
                                 for u in journal.items("unit").values()])))
                    return 4
                require((n.work/"choice").read_text()==marker and states==["finished"]*3 and
                        len(link.calls)==len(g.ledger.current())==3,"chain")
        print(canonical(dict(ok=True,simulation=True,calls=len(link.calls),
                  actions=states,native=run.finish,external=False,stopped=not n.running)))
    return 0


def inner(case,channels):
    home=Path(os.environ["HOME"])
    require(os.geteuid() and Path.cwd()==home and home.parent==Path("/tmp") and
            home.name.startswith("h01-") and socket.gethostname()=="sealed-lab" and
            {n for i,n in socket.if_nameindex()}<={"lo"},"controller")
    paired=case in ("b9-flash-dry", "b9-flash-paid")
    with Native(home,resume=True,personal=paired) as n:
        n.managed_slots=managed_slots.Controller(home,channels)
        try:
            c=Control(home/"private")
            require(c.root==n.root and c.identity==n.id,"identity")
            if case=="check":
                return asyncio.run(check(n,c))
            if paired or case in ("autonomy-dry", "autonomy-paid"):
                from . import deep_autonomy
                return asyncio.run(deep_autonomy.controller(n, c, live=case.endswith("-paid"), paired_b9=paired))
            from . import deep_trial
            asyncio.run(deep_trial.controller(n,c,one(case,deep_trial.CASES_INNER)))
            return 0
        finally:
            n.managed_slots.close()
