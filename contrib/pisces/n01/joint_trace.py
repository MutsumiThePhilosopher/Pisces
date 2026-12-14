"""Optional Headlong trajectory for bounded exercises on disposable data.

All data in this mode are local synthetic stimuli. Requests are appended
through Headlong's traj command before they reach the resident. The worker
gets one accepted step at a time, never a path or general trajectory reader.
A second process can replay the observed facts without sending effects.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess


def encode(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(",",":"))


def seal(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


class Trajectory:
    """Append only to a newly created, isolated Headlong identity."""
    def __init__(self,where):
        self.tool = Path(__file__).resolve().parents[3]/"bin"/"traj"
        if not self.tool.is_file():
            raise FileNotFoundError("Headlong bin/traj is required for trajectory mode")
        self.root = Path(where).absolute()
        self.root.mkdir(mode=0o700,exist_ok=False)
        records = self.root/"trajectories"
        records.mkdir(mode=0o700)
        self.env = dict(HOME=str(self.root),HEADLONG_HOME=str(self.root),PATH=os.defpath,
                        SHELLM_ENV="local",LANG="C.UTF-8",TRAJ_DIR=str(records))
        self.env["TRAJ_ID"] = self.command("new","--slug","pisces-n01").splitlines()[0]
        self.path = Path(self.command("path").strip())
        if not self.path.resolve().is_relative_to(records.resolve()):
            raise ValueError("unexpected Headlong path")
        self.at = self.path.stat().st_size
        self.sequence = 0
        self.parent = "0"*64

    def command(self,*args,data=None):
        out = subprocess.run([str(self.tool),*args],cwd=self.root,env=self.env,text=True,
                             input=data,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=20)
        if out.returncode:
            raise RuntimeError("Headlong trajectory command failed: "+args[0])
        return out.stdout

    def append(self,kind,payload):
        if kind not in ("input","output","restart","receipt") or self.sequence>=256:
            raise ValueError("bounded local exercise only")
        value = encode(payload)
        if len(value.encode("utf-8"))>70000:
            raise ValueError("oversized observation")
        record = dict(type="pisces-n01-"+kind,source="pisces-n01",part=self.sequence+1,
                      previous=self.parent,content=value)
        token = self.command("append",data=encode(record)).strip()
        with self.path.open("rb") as f:
            f.seek(self.at)
            line = f.readline(131072)
            if not line.endswith(b"\n") or f.read(1):
                raise ValueError("unexpected concurrent append")
            self.at = f.tell()
        raw = json.loads(line)
        if (raw["step_id"]!=token or any(raw.get(k)!=v for k,v in record.items())):
            raise ValueError("only verified synthetic records may reach the exercise")
        self.parent = seal(raw)
        self.sequence += 1
        return json.loads(raw["content"])

    def scan(self):
        # Verification only. Deliberately no arbitrary trajectory import API.
        parent = "0"*64
        with self.path.open("rb") as f:
            header = json.loads(f.readline())
            if header["step_id"]!=self.env["TRAJ_ID"]:
                raise ValueError("different identity")
            for number in range(1,self.sequence+1):
                row = json.loads(f.readline(131072))
                if (row["part"]!=number or row["source"]!="pisces-n01" or row["previous"]!=parent
                        or not row["type"].startswith("pisces-n01-")):
                    raise ValueError("invalid trajectory link")
                parent = seal(row)
                yield row["type"].removeprefix("pisces-n01-"),json.loads(row["content"])
            if f.read(1) or self.parent!=parent:
                raise ValueError("trajectory tail changed")


class Recorded:
    """Receive inputs from the committed stream. The examiner owns the effect."""
    def __init__(self,pipe,trajectory):
        self.pipe = pipe
        self.trajectory = trajectory
        self.ready = pipe.ready
        self.restores = pipe.restores

    def __call__(self,name,*args):
        step = self.trajectory.append("input",[name,*args])
        result = self.pipe(*step)
        return self.trajectory.append("output",result)

    def reboot(self):
        self.pipe.reboot()
        event = self.restores[-1]
        self.trajectory.append("restart",dict(size=event["size"],point=event["state"]))


def replay(args,trajectory):
    """Recompute resident outputs only. There is no file or calendar executor."""
    from .joint_trial import Pipe
    pairs = 0
    declarations = 0
    accepted = 0
    awaiting = False
    results = hashlib.sha256()
    with Pipe(args) as check:
        for kind,data in trajectory.scan():
            if kind=="input" and not awaiting:
                key = data[0]
                if key in ("save","recover","quit"):
                    raise ValueError("checkpoint commands are not replayable effects")
                answer = check(*data)
                awaiting = True
            elif kind=="output" and awaiting:
                if encode(answer)!=encode(data):
                    raise ValueError("replayed answer mismatch at "+str(pairs))
                results.update(encode(answer).encode())
                pairs += 1
                awaiting = False
                declarations += int(key=="release" and answer is not None)
                accepted += int(key=="outcome" and answer is not None)
            elif kind=="restart" and not awaiting:
                # Compare recorded cold start against uninterrupted latent state.
                if seal(check("status"))!=data["point"]:
                    raise ValueError("cross-process boundary mismatch")
            else:
                raise ValueError("invalid exchange ordering")
        if awaiting or declarations!=accepted:
            raise ValueError("unsettled exercise")
    return dict(records=trajectory.sequence,pairs=pairs,accepted=accepted,
                replayed_effects=0,resident_digest=results.hexdigest(),chain=trajectory.parent)
