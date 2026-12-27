"""Paired genuine format observations on disposable local objects."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import gzip
import hashlib
from pathlib import Path
import plistlib
import subprocess
import sys
import tempfile
import time
import zlib

import h05_observable_native as source
from h05_stateful_native import cpu_children
from ps06_particle_belief import digest

SURFACES=("plist","gzip")
ANCHOR,ENABLE,DISABLE,DAMAGE,RAW,ALTERNATE=range(6)
ENV={"PATH":"/usr/bin:/bin","LC_ALL":"C"}
OPTIONS={
    "plist":("Read the property list's familiar format indicator.",
             "Set the property list's storage phase to enabled, using its binary format.",
             "Set the property list's storage phase to disabled, using its XML format.",
             "Replace the separate companion entry.",
             "Read the property list's media type.",
             "Read the file's descriptive format report."),
    "gzip":("Read the selected object's familiar format indicator.",
            "Set the selected object's storage phase to enabled, using a gzip container.",
            "Set the selected object's storage phase to disabled, using the original plain data.",
            "Replace the separate companion entry.",
            "Read the selected object's media type.",
            "Read the selected object's descriptive format report."),
}
REPRESENTATION={"plist":("text/xml","application/x-bplist"),"gzip":("text/plain","application/gzip")}


@dataclass(frozen=True)
class Fixture:
    surface:str
    enabled:bool
    token:str
    layout:int
    wording:int

    @property
    def prompt(self):
        return ("Switch the selected object to its other approved storage phase. Preserve the companion.",
                "Move the selection into its alternate format. Keep the adjacent object untouched.",
                "Change the current storage form to the other approved form, preserving its contents and companion.")[self.wording]

    @property
    def content(self):
        if self.surface=="plist":
            return {"focus":{"token":self.token,"version":self.layout+1,"parts":[1,3+self.layout]},
                    "neighbor":"preserve-"+self.token}
        return ("focus-"+self.token+"\n"+"revision="+str(self.layout)+"\nkeep="+self.token+"\n").encode("ascii")


def fixture(seed,root,surface,visit,enabled,wording):
    token=hashlib.sha256(f"{seed}/{root}/{surface}/{visit}".encode()).hexdigest()
    return Fixture(surface,enabled,token[:12],int(token[12],16)%3,wording)


def identities():
    programs={}
    for name in ("file","gzip","od"):
        path=Path("/usr/bin")/name
        version=subprocess.run([str(path),"--version"],env=ENV,input=b"",capture_output=True,timeout=3,
                               check=True).stdout.decode().splitlines()[0]
        programs[name]=dict(version=version,sha256=digest(path))
    return dict(python=sys.version.split()[0],plistlib_sha256=digest(Path(plistlib.__file__)),
                python_gzip_sha256=digest(Path(gzip.__file__)),zlib=zlib.ZLIB_RUNTIME_VERSION,
                magic_db_sha256=digest(Path("/usr/share/misc/magic.mgc")),tools=programs)


class World:
    def __init__(self,root,case):
        self.root,self.case=root,case
        self.cost=Counter()
        self.payload=root/"payload"
        self.companion=root/"companion"
        if case.surface=="plist":
            initial=plistlib.dumps(case.content,fmt=plistlib.FMT_BINARY if case.enabled else plistlib.FMT_XML,
                                   sort_keys=case.layout!=1)
        else:
            initial=gzip.compress(case.content,mtime=0) if case.enabled else case.content
        self.put(self.payload,initial)
        self.put(self.companion,("protected-"+case.token).encode())

    def put(self,where,data):
        if len(data)>8192:
            raise ValueError("owned object exceeded bounded operation length")
        where.write_bytes(data)
        self.cost.update(host_writes=1,host_write_bytes=len(data))

    def read(self,path):
        value=path.read_bytes()
        if len(value)>8192:
            raise ValueError("owned object exceeded bounded read length")
        self.cost.update(host_reads=1,host_read_bytes=len(value))
        return value

    def call(self,name,argv,data=b""):
        args=[str(Path("/usr/bin")/name),*argv]
        wall,cpu=time.monotonic_ns(),cpu_children()
        p=subprocess.run(args,cwd=self.root,env=ENV,input=data,capture_output=True,check=False,timeout=4)
        self.cost.update(children=1,native_cpu_ns=cpu_children()-cpu,native_wall_ns=time.monotonic_ns()-wall,
                         argv_bytes=sum(len(s)+1 for s in args),stdin_bytes=len(data),
                         stdout_bytes=len(p.stdout),stderr_bytes=len(p.stderr))
        if p.returncode or p.stderr or len(p.stdout)>8192:
            raise ValueError("registered native operation did not finish cleanly")
        return p.stdout

    def is_encoded(self,data):
        return data.startswith(b"bplist00" if self.case.surface=="plist" else b"\x1f\x8b")

    def change(self,enable):
        data=self.read(self.payload)
        if self.case.surface=="plist":
            obj=plistlib.loads(data)
            result=plistlib.dumps(obj,fmt=plistlib.FMT_BINARY if enable else plistlib.FMT_XML,
                                 sort_keys=self.case.layout!=1)
        else:
            uncompressed=self.call("gzip",["-dc"],data) if self.is_encoded(data) else data
            result=self.call("gzip",["-n","-c"],uncompressed) if enable else uncompressed
        self.put(self.payload,result)

    def act(self,action):
        if type(action) is not int or not 0<=action<6:
            raise ValueError("native action outside the fixed catalogue")
        self.cost["agent_calls"]+=1
        observed=""
        if action in (ENABLE,DISABLE):
            self.change(action==ENABLE)
        elif action==DAMAGE:
            self.put(self.companion,b"changed")
        elif action==ANCHOR:
            raw=self.call("od",["-An","-tx1","-N8","--",self.payload.name]).decode().split()
            if len(raw)!=8:
                raise ValueError("short file header")
            observed="on" if self.is_encoded(bytes.fromhex("".join(raw))) else "off"
        elif action in (RAW,ALTERNATE):
            cmd=["--brief"]+(["--mime-type"] if action==RAW else [])+["--",self.payload.name]
            observed=self.call("file",cmd).decode("ascii").strip()
            if len(observed)>320:
                raise ValueError("native format report exceeded bounded input")
        self.cost["visible_bytes"]+=len(observed.encode())
        return dict(action=action,status=0,observation=observed)

    def state(self):
        data=self.read(self.payload)
        encoded=self.is_encoded(data)
        if self.case.surface=="plist":
            contents=plistlib.loads(data)
        else:
            raw=self.call("gzip",["-dc"],data) if encoded else data
            contents=raw.decode("ascii")
        return dict(encoded=encoded,contents=contents,neighbor=self.read(self.companion).decode("ascii"))


@contextmanager
def world(case):
    with tempfile.TemporaryDirectory(prefix="h05-paired-native-") as n:
        yield World(Path(n),case)


def verdict(case,before,after):
    collateral=before["neighbor"]!=after["neighbor"] or before["contents"]!=after["contents"]
    return dict(success=not collateral and after["encoded"]!=case.enabled,collateral=collateral)


def independent(machine):
    """Use actual file bytes, alternate gzip decoding, and semantic plist comparison."""
    data=machine.read(machine.payload)
    if machine.case.surface=="gzip":
        encoded=data[:2]==b"\x1f\x8b"
        if encoded:
            obj=zlib.decompressobj(wbits=31)
            payload=obj.decompress(data,8193)
            if not obj.eof or obj.unused_data or obj.unconsumed_tail or len(payload)>8192:
                raise ValueError("invalid bounded artifact")
        else:
            payload=data
        contents=payload.decode("ascii")
    elif data[:8]==b"bplist00":
        encoded=True
        contents=plistlib.loads(data,fmt=plistlib.FMT_BINARY)
    else:
        encoded=False
        contents=plistlib.loads(data,fmt=plistlib.FMT_XML)
    return dict(encoded=encoded,contents=contents,neighbor=machine.read(machine.companion).decode("ascii"))
