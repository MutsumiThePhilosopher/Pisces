"""Local single-writer command stream with no environment or scoring imports."""
import json
from pathlib import Path
import sys

import torch

from . import relay_run
from .joint_live import Bundle,Condition,Resident


def parser():
    p = relay_run.parser()
    for name in ("forecast","filter","workspace"):
        p.add_argument(name,type=Path)
    for name in ("model","reader","book"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--threads",type=int,default=1)
    return p


class Session:
    """Both speeds submit to the original coordinator in one process."""
    def __init__(self,args):
        torch.set_num_threads(1)
        self.base = Bundle.mount(args)
        self.actor = None
        self.speaker = None
        self.home = args.home
        if any((args.model,args.reader,args.book)):
            if not all((args.model,args.reader,args.book)):
                raise ValueError("supply all native reader weights together")
            from .duplex_worker import Speaker
            self.speaker = Speaker(args.model,self.base.models.stream.decoder,args.resolver,
                                   args.reader,args.book,args.threads)

    @torch.no_grad()
    def handle(self,name,*values):
        if name=="new":
            if self.actor is not None and (self.actor.pending or self.actor.current or self.actor.exposure):
                raise PermissionError("settle the previous activity first")
            self.actor = Resident(self.base,Condition(**values[0]))
            return self.base.signature
        if name=="recover":
            if self.actor is not None:
                raise PermissionError("a restore must be cold")
            self.actor = Resident.recover(self.base,self.home,values[0])
            return self.actor.signature()
        if self.actor is None:
            raise PermissionError("start or resume first")
        a = self.actor
        if name=="save":
            return a.checkpoint(self.home)
        if name=="ask":
            question,native = values
            if native and self.speaker is None:
                raise ValueError("the requested large reader is unavailable")
            return a.begin(question,self.speaker if native else None)
        if name=="release":
            # Emit a single accepted operation. This owner cannot perform
            # anything itself. The local executor checks the capability.
            return a.release(values[0],lambda channel,page:dict(channel=channel,page=page))
        operations = dict(experience=a.practice,notice=a.notice,probe=a.investigate,seek=a.seek,
                          return_file=a.delivered,wait=a.step,withdraw=a.revoke,preview=a.preview,
                          outcome=a.observed_page,follow=a.consequence,status=a.signature)
        if name not in operations:
            raise ValueError("unknown command")
        return operations[name](*values)


def respond(value):
    print(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(",",":")),flush=True)


if __name__=="__main__":
    cli = parser()
    cli.add_argument("home",type=Path)
    live = Session(cli.parse_args())
    respond(dict(signature=live.base.signature,native=live.speaker is not None))
    for row in sys.stdin:
        if len(row)>32768:
            raise ValueError("oversized command")
        cmd,*values = json.loads(row)
        if cmd=="quit":
            break
        respond(live.handle(cmd,*values))
