"""Bounded, offline real-time experiment. Worker sees no private scene generator."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from . import crossday,crossday_world
from .backbone import file_id,resources
from .crossday_world import Course,LENGTHS
from .relay_run import parser

PARAMETERS = ("adapter","table","tokenizer","resolver","inquiry","service","reasoning")


class Remote:
    def __init__(self,args,checkpoint=None):
        command = [sys.executable,"-B","-m","n01.crossday",*(str(getattr(args,k)) for k in PARAMETERS),
                   "--rooms",str(len(args.spans)),"--root",str(args.folder)]
        if checkpoint:
            command.extend(["--restore",checkpoint["index"],"--after",str(checkpoint["tick"])])
        self.child = subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                      text=True,bufsize=1)
        try:
            self.info = json.loads(self.child.stdout.readline())
            if self.info["interpreter"]!=file_id(crossday.__file__):
                raise ValueError("different observer")
            if checkpoint and self.info["ready"]!=checkpoint["summary"]:
                raise ValueError("new observer did not recover exact state")
        except BaseException:
            self.abort()
            raise

    def __call__(self,name,*args):
        print(json.dumps([name,*args],allow_nan=False),file=self.child.stdin,flush=True)
        response = self.child.stdout.readline()
        if not response:
            raise EOFError("observer exited")
        return json.loads(response)

    def close(self):
        result = self("final")
        self.child.stdin.close()
        if self.child.wait(timeout=60)!=0:
            raise ValueError("unexpected worker exit")
        self.child.stdout.close()
        return result

    def abort(self):
        if self.child.poll() is None:
            self.child.terminate()
            self.child.wait(timeout=20)
        self.child.stdin.close()
        self.child.stdout.close()


def source():
    from . import relay_world,transfer
    return dict(launcher=file_id(__file__),worker=file_id(crossday.__file__),course=file_id(crossday_world.__file__),
                scenes=file_id(relay_world.__file__),changes=file_id(transfer.__file__))


def utc():
    return datetime.now(timezone.utc).isoformat()


def run(args):
    if not args.fast and (args.ticks!=1440 or tuple(args.spans)!=LENGTHS or args.seed!=9178031):
        raise ValueError("recorded clock protocol required")
    course = Course(args.seed,args.ticks,args.spans)
    args.folder.mkdir(mode=0o700,exist_ok=False)
    began = time.monotonic()
    remote = Remote(args)
    sample_file = args.folder/"samples.jsonl"
    checkpoints,epochs,reboots = [],[],[]
    required = False
    try:
        spec = dict(sources=source(),observer=remote.info["model"],seed=args.seed,ticks=args.ticks,
                    spans=args.spans,mode="synthetic" if args.fast else "wall",step=30.,begin=utc())
        (args.folder/"protocol.json").write_text(json.dumps(spec,allow_nan=False,indent=2))
        origin = time.monotonic()
        slips = []
        with sample_file.open("x") as ledger:
            for tick in range(args.ticks+1):
                # This is a time sampling interval within a finite experiment.
                # Offline runs supply the same intervals without waiting.
                target = tick*spec["step"]
                if args.fast:
                    now = target
                else:
                    due = origin+target-time.monotonic()
                    if due>0:
                        time.sleep(due)
                    now = time.monotonic()-origin
                slips.append(now-target)
                started = time.monotonic()
                digest = course.step(tick,now,remote)
                entry = dict(tick=tick,now=now,events=digest,finished=len(course.outcomes),
                             pending=bool(course.detail),compute=time.monotonic()-started)
                # One restart when a service ticket is pending, plus a
                # predeclared ordinary change of process halfway through.
                recover = (not required and course.detail is not None) or tick==args.ticks//2
                if recover or tick%120==0 or tick==args.ticks:
                    before = time.monotonic()
                    record = remote("save")
                    record["tick"] = tick
                    if record["summary"]["pending"]!=bool(course.detail):
                        raise ValueError("pending decision mismatch")
                    checkpoints.append(record)
                    entry["checkpoint"] = record
                    if recover:
                        required = required or bool(course.detail)
                        epochs.append(remote.close())
                        remote = Remote(args,record)
                        reboots.append(dict(tick=tick,waiting=bool(course.detail),
                                            elapsed=time.monotonic()-before,digest=remote.info["ready"]["digest"]))
                    print("sample",tick,round(now,3),len(course.outcomes),bool(course.detail),record["summary"]["digest"][:12],
                          file=sys.stderr,flush=True)
                print(json.dumps(entry,separators=(",",":"),allow_nan=False),file=ledger,flush=True)
        end = utc()
        final = remote.close()
        epochs.append(final)
        if final["state"]["open"] or final["state"]["pending"]:
            raise ValueError("abandoned activity")
        result = course.summary()
        if checkpoints[-1]["summary"]!=final["state"]:
            raise ValueError("last checkpoint differs")
        return dict(protocol=spec,end=end,observed_seconds=final["state"]["now"],elapsed=time.monotonic()-began,
                    delays=dict(max=max(slips),p50=sorted(slips)[len(slips)//2]),restarts=reboots,
                    recovery_with_live_request=required,epochs=epochs,snapshots=checkpoints,results=result,
                    resources=resources(),worker_cpu_s=sum(x["resources"]["process_cpu_s"] for x in epochs),
                    records=file_id(sample_file),stored=sum(f.stat().st_size for f in args.folder.rglob("*") if f.is_file()),
                    limits="Synthetic calendars, fixed channels, wall intervals only in wall mode, no external actions.")
    finally:
        remote.abort()
        course.close()


if __name__=="__main__":
    cli = parser()
    cli.set_defaults(seed=9178031)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--fast",action="store_true")
    cli.add_argument("--ticks",type=int,default=1440)
    cli.add_argument("--spans",nargs="+",type=int,default=LENGTHS)
    print(json.dumps(run(cli.parse_args()),allow_nan=False,indent=2))
