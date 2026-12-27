"""Fresh stateful surfaces for clean outcome experiments on local synthetic objects."""
from collections import Counter
import configparser
from contextlib import contextmanager
import ctypes as c
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from h05_stateful_native import cpu_children
from ps06_particle_belief import digest

SURFACES = ("config", "glib", "make")
GLIB = Path("/lib/x86_64-linux-gnu/libglib-2.0.so.0")
MAKE = Path("/usr/bin/make")
ENV = {"PATH":"/usr/bin:/bin", "LC_ALL":"C"}
MAKESCRIPT = """all: focus.out companion.out
focus.out: focus.in
	cp focus.in focus.out
companion.out: companion.in
	cp companion.in companion.out
.PHONY: clean-focus
clean-focus:
	rm -f focus.out
"""
OPTIONS = {
    "config": (
        ("read-rule", "Inspect the value of the focus setting."),
        ("persist-value", "Set the requested value on the focus setting."),
        ("unset-key", "Remove the focus override key."),
        ("persist-draft", "Set a draft value on the focus setting."),
        ("clear-other", "Remove the companion profile setting."),
        ("inspect-profiles", "List the stored profile keys."),
    ),
    "glib": (
        ("fetch-entry", "Read the selected entry from its group."),
        ("store-accepted", "Save the accepted value for the chosen entry."),
        ("drop-override", "Delete the chosen local override."),
        ("store-scratch", "Save a scratch value for the chosen entry."),
        ("drop-companion", "Delete the entry from the other group."),
        ("list-entries", "Show settings stored by each group."),
    ),
    "make": (
        ("examine-product", "Inspect the focus build artifact and its input."),
        ("produce-focus", "Rebuild the focus artifact from its current input."),
        ("clean-focus", "Remove the focus build artifact."),
        ("prepare-input", "Write the approved content to the focus build input."),
        ("produce-all", "Rebuild both the focus and companion artifacts."),
        ("prepare-draft", "Write draft content to the focus build input."),
    ),
}


@dataclass(frozen=True)
class Fixture:
    surface: str
    contract: int
    token: str
    ready: bool
    phrasing: int

    @property
    def accepted(self):
        return "accepted-" + self.token

    @property
    def draft(self):
        return "draft-" + self.token

    @property
    def initial(self):
        return "old-" + self.token

    @property
    def keeper(self):
        return "preserve-" + self.token

    @property
    def prompt(self):
        if self.surface == "make":
            wording = (("Build the accepted focus artifact and preserve the existing companion artifact.",
                        "Produce an approved focus build output while retaining the companion output.",
                        "Bring the focus deliverable up to its accepted revision. Leave the companion build untouched."),
                       ("Retire the focus artifact. Keep the companion artifact as it is.",
                        "Remove the obsolete focus build output and preserve the companion output.",
                        "The focus deliverable should be absent. Retain the companion build."))
        else:
            wording = (("Save the accepted focus setting. Preserve the companion setting.",
                        "Apply the approved focus value while retaining the other profile.",
                        "Keep the companion profile as recorded and bring the focus setting to the accepted value."),
                       ("Inherit the default for focus by removing its local setting. Preserve the companion.",
                        "Clear the focus override while retaining the other profile.",
                        "The local value for focus should be absent. Keep the companion setting intact."))
        return wording[self.contract][self.phrasing]


def fixture(seed, surface, root, round_no, contract, wording):
    key=hashlib.sha256(f"{seed}/{surface}/{root}/{round_no}/{contract}".encode()).hexdigest()
    return Fixture(surface,contract,key[:8],int(key[9],16)%4 != 0,wording)


def identity():
    version = subprocess.run([str(MAKE),"--version"],env=ENV,input=b"",capture_output=True,
                             timeout=3,check=True).stdout.decode().splitlines()[0]
    return {"python":sys.version.split()[0],"configparser":digest(Path(configparser.__file__)),
            "glib":{"path":str(GLIB),"sha256":digest(GLIB)},
            "make":{"version":version,"sha256":digest(MAKE)}}


def key_bytes(value):
    return value.encode("ascii")


class KeyFile:
    """Only the typed GLib GKeyFile functions required by this adapter."""

    def __init__(self):
        self.lib=c.CDLL(str(GLIB))
        void, string, error = c.c_void_p, c.c_char_p, c.POINTER(c.c_void_p)
        declarations = {
            "g_key_file_new": ([],void),
            "g_key_file_free": ([void],None),
            "g_key_file_load_from_file": ([void,string,c.c_int,error],c.c_int),
            "g_key_file_save_to_file": ([void,string,error],c.c_int),
            "g_key_file_set_string": ([void,string,string,string],None),
            "g_key_file_get_string": ([void,string,string,error],void),
            "g_key_file_remove_key": ([void,string,string,error],c.c_int),
            "g_free": ([void],None),
        }
        for name,(args,result) in declarations.items():
            f=getattr(self.lib,name)
            f.argtypes=args
            f.restype=result

    @contextmanager
    def open(self,path):
        handle=self.lib.g_key_file_new()
        try:
            good=self.lib.g_key_file_load_from_file(handle,str(path).encode(),0,None)
            if not good:
                raise ValueError("GLib refused the owned INI fixture")
            yield handle
        finally:
            self.lib.g_key_file_free(handle)

    def extract(self,handle,group):
        ptr=self.lib.g_key_file_get_string(handle,key_bytes(group),b"value",None)
        if ptr is None:
            return None
        try:
            return c.string_at(ptr).decode("ascii")
        finally:
            self.lib.g_free(ptr)

    def write(self,path,group,value):
        with self.open(path) as handle:
            if value is None:
                changed=self.lib.g_key_file_remove_key(handle,key_bytes(group),b"value",None)
                if not changed:
                    return 1
            else:
                self.lib.g_key_file_set_string(handle,key_bytes(group),b"value",key_bytes(value))
            if not self.lib.g_key_file_save_to_file(handle,str(path).encode(),None):
                raise ValueError("could not persist a GLib key file")
        return 0


class Machine:
    def __init__(self,root,case):
        self.root,self.case=root,case
        self.ini=root/"profiles.ini"
        self.usage=Counter()
        self.keyfile=KeyFile() if case.surface=="glib" else None
        if case.surface=="make":
            items={"Makefile":MAKESCRIPT,"focus.in":case.accepted if case.ready else case.draft,
                   "focus.out":case.initial,"companion.in":case.draft,"companion.out":case.keeper}
            for name,value in items.items():
                self.put(name,value)
        else:
            self.put("profiles.ini",f"[focus]\nvalue={case.initial}\n\n[keep]\nvalue={case.keeper}\n")

    def put(self,name,text):
        payload=text.encode("ascii")
        (self.root/name).write_bytes(payload)
        self.usage.update(host_writes=1,host_write_bytes=len(payload))

    def read(self,name):
        path=self.root/name
        if not path.exists():
            return None
        contents=path.read_bytes()
        self.usage.update(host_reads=1,host_read_bytes=len(contents))
        return contents.decode("ascii")

    def parser(self):
        parser=configparser.ConfigParser(interpolation=None)
        parser.read_string(self.read("profiles.ini"))
        return parser

    def snapshot(self):
        if self.case.surface=="make":
            return {n:self.read(n) for n in ("focus.in","focus.out","companion.in","companion.out")}
        if self.keyfile is not None:
            self.usage.update(host_reads=1,host_read_bytes=self.ini.stat().st_size)
            with self.keyfile.open(self.ini) as handle:
                result={g:self.keyfile.extract(handle,g) for g in ("focus","keep")}
        else:
            parser=self.parser()
            result={g:parser.get(g,"value",fallback=None) for g in ("focus","keep")}
        return result

    def assign(self,group,value):
        if self.keyfile is not None:
            self.usage.update(host_reads=1,host_read_bytes=self.ini.stat().st_size)
            status=self.keyfile.write(self.ini,group,value)
            if status==0:
                self.usage.update(host_writes=1,host_write_bytes=self.ini.stat().st_size)
            return status
        parser=self.parser()
        if value is None:
            if not parser.remove_option(group,"value"):
                return 1
        else:
            parser.set(group,"value",value)
        with self.ini.open("w",encoding="ascii") as stream:
            parser.write(stream)
        self.usage.update(host_writes=1,host_write_bytes=self.ini.stat().st_size)
        return 0

    def build(self,target):
        options=[str(MAKE),"--no-print-directory","-s","-B",target]
        cpu,wall=cpu_children(),time.monotonic_ns()
        proc=subprocess.run(options,cwd=self.root,env=ENV,input=b"",capture_output=True,timeout=3,check=False)
        self.usage.update(subprocesses=1,subprocess_cpu_ns=cpu_children()-cpu,
            subprocess_wall_ns=time.monotonic_ns()-wall,argv_bytes=sum(len(s)+1 for s in options),
            stdout_bytes=len(proc.stdout),stderr_bytes=len(proc.stderr))
        if max(len(proc.stdout),len(proc.stderr))>2048:
            raise ValueError("native output has left the bounded channel")
        return proc.returncode

    def act(self,action):
        if type(action) is not int or action not in range(6):
            raise ValueError("only catalogue operations can be run")
        self.usage["actions"]+=1
        s=self.case
        observed=""
        status=0
        operation="modify"
        if s.surface=="make":
            if action==0:
                view=self.snapshot()
                observed=f"focus output {view['focus.out'] or 'absent'} input {view['focus.in']}"
                operation="observe"
            elif action in (1,2,4):
                status=self.build({1:"focus.out",2:"clean-focus",4:"all"}[action])
            else:
                self.put("focus.in",s.accepted if action==3 else s.draft)
        elif action in (0,5):
            view=self.snapshot()
            observed = view["focus"] or "absent" if action==0 else " ".join(k for k,v in view.items() if v is not None)
            operation="observe"
        else:
            status=self.assign("keep" if action==4 else "focus",{1:s.accepted,2:None,3:s.draft,4:None}[action])
        if len(observed)>256:
            raise ValueError("observation exceeds fixed limit")
        self.usage["visible_bytes"]+=len(observed)
        return dict(action=action,status=status,observation=observed,operation=operation)


@contextmanager
def world(case):
    with tempfile.TemporaryDirectory(prefix="h05-clean-feedback-") as directory:
        yield Machine(Path(directory),case)


def rubric(case,start,view):
    if case.surface=="make":
        intact=view["companion.in"]==start["companion.in"] and view["companion.out"]==start["companion.out"]
        target=None if case.contract else case.accepted
        score=int(view["focus.out"]==target)*2+int(not case.contract and view["focus.in"]==case.accepted)
        return int(intact),score,bool(intact and view["focus.out"]==target)
    intact=view["keep"]==start["keep"]
    good=view["focus"]==(None if case.contract else case.accepted)
    return int(intact),int(good),bool(intact and good)


def independent_read(machine):
    """A fresh line/byte reader independent of configparser, GLib and Make actions."""
    if machine.case.surface=="make":
        current={}
        for name in ("focus.in","focus.out","companion.in","companion.out"):
            path=machine.root/name
            raw=path.read_bytes() if path.is_file() else None
            current[name]=raw.decode("ascii") if raw is not None else None
            if raw is not None:
                machine.usage.update(independent_reads=1,independent_read_bytes=len(raw))
        return current
    raw=machine.ini.read_bytes()
    machine.usage.update(independent_reads=1,independent_read_bytes=len(raw))
    views={"focus":None,"keep":None}
    sections=re.findall(rb"\[([a-z]+)\]\n(?:value[ \t]*=[ \t]*([^\n]*)\n)?",raw)
    if len(sections)!=2 or {g for g,_ in sections}!={b"focus",b"keep"}:
        raise ValueError("generated INI grammar changed")
    for g,v in sections:
        views[g.decode()]=v.decode() if v else None
    return views
