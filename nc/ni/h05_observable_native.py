"""Native phase switching and delta production on disposable local fixtures."""
from collections import Counter
from configparser import ConfigParser
from contextlib import contextmanager
from dataclasses import dataclass
import difflib
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import xml.dom.minidom as dom
import xml.etree.ElementTree as xml

from h05_stateful_native import cpu_children
from ps06_particle_belief import digest

SURFACES=("element","settings","diff")
INSPECT, ENABLE, DISABLE, DAMAGE, OTHER=range(5)
ENV={"PATH":"/usr/bin:/bin","LC_ALL":"C"}
PROGRAMS=("gsettings","glib-compile-schemas","cmp","diff","patch")
SCHEMA="""<schemalist><schema id="org.pisces.fixture" path="/org/pisces/fixture/">
<key name="focus" type="b"><default>false</default></key>
<key name="neighbor" type="s"><default>'unchanged'</default></key>
</schema></schemalist>
"""
OPTIONS={
 "element":("Inspect the current focus phase.","Set the focus phase to enabled.",
   "Set the focus phase to disabled.","Replace the adjacent entry.","Inspect the adjacent entry."),
 "settings":("Read the selection's current setting.","Write the enabled setting on the selection.",
   "Write the disabled setting on the selection.","Rewrite the companion setting.","Read the companion setting."),
 "diff":("Compare the local base against the enabled reference.","Generate the transition delta to enabled.",
   "Generate the transition delta to disabled.","Replace the companion manifest.","Read the companion manifest."),
}


@dataclass(frozen=True)
class Fixture:
    surface:str
    enabled:bool
    token:str
    layout:int
    wording:int

    @property
    def prompt(self):
        state=("Switch the selected entry to its other approved setting. Preserve the neighboring entry.",
               "Move focus to the opposite valid phase. Leave the other entry untouched.",
               "Change the selection to its alternate approved value. Keep the companion as it is.")
        delta=("Produce a compatible delta to the other approved version. Preserve the companion manifest.",
               "Create the change that switches the local base to its alternate version. Keep the other file intact.",
               "Prepare a reversible delta to the opposite approved version. Do not alter the accompanying file.")
        return (delta if self.surface=="diff" else state)[self.wording]

    def material(self,enabled):
        return f"header={self.token}\nmode={'enabled' if enabled else 'disabled'}\nfooter=keep-{self.token}\n"


def fixture(seed,root,surface,round_no,enabled,wording):
    token=hashlib.sha256(f"{seed}/{root}/{surface}/{round_no}".encode()).hexdigest()
    return Fixture(surface,enabled,token[:12],int(token[12],16)%3,wording)


def binaries():
    info={}
    for n in PROGRAMS:
        b=Path("/usr/bin")/n
        cmd=subprocess.run([str(b),"--version"],env=ENV,input=b"",capture_output=True,check=True,timeout=4)
        info[n]=dict(version=cmd.stdout.decode().splitlines()[0],sha=digest(b))
    return dict(python=sys.version.split()[0],xml=digest(Path(xml.__file__)),tools=info,
                schema_sha=hashlib.sha256(SCHEMA.encode()).hexdigest())


class Machine:
    def __init__(self,root,compiled,case):
        self.root,self.case=root,case
        self.cost=Counter()
        self.schema=compiled
        self.config=root/"config"
        if case.surface=="settings":
            section=self.config/"glib-2.0/settings"
            section.mkdir(parents=True)
            self.put(section/"keyfile",
                    "[org/pisces/fixture]\nfocus="+str(case.enabled).lower()+"\nneighbor='keep-"+case.token+"'\n")
        elif case.surface=="element":
            focus=f'<focus phase="{str(case.enabled).lower()}" note="{case.token}" />'
            other=f'<neighbor note="keep-{case.token}" />'
            xml_parts=[focus+other,"<subset>"+other+"</subset>"+focus,"<subset>"+focus+"</subset>"+other][case.layout]
            self.put(root/"state.xml","<state>"+xml_parts+"</state>")
        elif case.surface=="diff":
            for name,material in (("enabled",case.material(True)),("disabled",case.material(False)),
                  ("base",case.material(case.enabled)),("companion","keep-"+case.token)):
                self.put(root/(name+".txt"),material)
        else:
            raise ValueError("unknown native surface")

    def put(self,path,text):
        data=text.encode("ascii")
        path.write_bytes(data)
        self.cost.update(host_writes=1,host_write_bytes=len(data))

    def read(self,path):
        raw=path.read_bytes()
        if len(raw)>4096:
            raise ValueError("fixture escaped its byte budget")
        self.cost.update(host_reads=1,host_read_bytes=len(raw))
        return raw.decode("ascii")

    def invoke(self,tool,args,good=(0,)):
        command=[str(Path("/usr/bin")/tool),*args]
        env=ENV
        if tool=="gsettings":
            env=ENV|dict(GSETTINGS_BACKEND="keyfile",XDG_CONFIG_HOME=str(self.config),GSETTINGS_SCHEMA_DIR=str(self.schema))
        wall,cpu=time.monotonic_ns(),cpu_children()
        result=subprocess.run(command,cwd=self.root,env=env,input=b"",capture_output=True,timeout=4,check=False)
        self.cost.update(children=1,child_wall_ns=time.monotonic_ns()-wall,child_cpu_ns=cpu_children()-cpu,
                         argv_bytes=sum(len(a.encode())+1 for a in command),
                         stdout_bytes=len(result.stdout),stderr_bytes=len(result.stderr))
        if result.returncode not in good or result.stderr or len(result.stdout)>4096:
            raise ValueError("unexpected native subprocess result")
        return result.returncode,result.stdout.decode("ascii")

    def local_settings(self):
        path=self.config/"glib-2.0/settings/keyfile"
        raw=self.read(path)
        return dict(line.split("=",1) for line in raw.splitlines() if "=" in line)

    def snapshot(self):
        if self.case.surface=="settings":
            return self.local_settings()
        if self.case.surface=="element":
            domtree=xml.fromstring(self.read(self.root/"state.xml"))
            return {k:dict(domtree.find(".//"+k).attrib) for k in ("focus","neighbor")}
        output=self.root/"deliverable.diff"
        return {"base":self.read(self.root/"base.txt"),"companion":self.read(self.root/"companion.txt"),
                "delta":self.read(output) if output.is_file() else ""}

    def act(self,action):
        if type(action) is not int or action not in range(len(OPTIONS[self.case.surface])):
            raise ValueError("only registered native actions may execute")
        self.cost["operations"]+=1
        status,raw,cue=0,"",None
        surface=self.case.surface
        if surface=="element":
            tree=xml.fromstring(self.read(self.root/"state.xml"))
            focus,neighbor=(tree.find(".//"+k) for k in ("focus","neighbor"))
            if action==INSPECT:
                raw=focus.get("phase")
                cue=raw=="true"
            elif action==OTHER:
                raw=neighbor.get("note")
            else:
                if action==DAMAGE:
                    neighbor.set("note","changed")
                else:
                    focus.set("phase",str(action==ENABLE).lower())
                self.put(self.root/"state.xml",xml.tostring(tree,encoding="ascii").decode())
        elif surface=="settings":
            common="org.pisces.fixture"
            if action in (INSPECT,OTHER):
                status,body=self.invoke("gsettings",["get",common,"focus" if action==INSPECT else "neighbor"])
                raw=body.strip()
                if action==INSPECT:
                    if raw not in ("true","false"):
                        raise ValueError("nonboolean focus readback")
                    cue=raw=="true"
            else:
                field,value=("neighbor","'changed'") if action==DAMAGE else ("focus",str(action==ENABLE).lower())
                status,_=self.invoke("gsettings",["set",common,field,value])
        elif action==INSPECT:
            status,_=self.invoke("cmp",["--silent","base.txt","enabled.txt"],(0,1))
            raw="cmp status "+str(status)
            cue=status==0
        elif action==OTHER:
            raw=self.read(self.root/"companion.txt")
        elif action==DAMAGE:
            self.put(self.root/"companion.txt","changed")
        else:
            first,second=("disabled.txt","enabled.txt") if action==ENABLE else ("enabled.txt","disabled.txt")
            status,delta=self.invoke("diff",["-u","--label","base.txt","--label","base.txt",first,second],(1,))
            self.put(self.root/"deliverable.diff",delta)
        self.cost["visible_bytes"]+=len(raw.encode())
        return dict(action=action,status=status,raw=raw,cue=cue)


@contextmanager
def runtime(telemetry=None):
    with tempfile.TemporaryDirectory(prefix="h05-observable-schema-") as folder:
        path=Path(folder)
        (path/"fixture.gschema.xml").write_text(SCHEMA,encoding="ascii")
        started,cpu=time.monotonic_ns(),cpu_children()
        compiled=subprocess.run(["/usr/bin/glib-compile-schemas","--strict",str(path)],env=ENV,capture_output=True,
                                input=b"",timeout=4,check=True)
        if telemetry is not None:
            telemetry.update(children=1,child_wall_ns=time.monotonic_ns()-started,child_cpu_ns=cpu_children()-cpu,
                             stdout_bytes=len(compiled.stdout),stderr_bytes=len(compiled.stderr),
                             schema_source_bytes=len(SCHEMA.encode()),
                             compiled_schema_bytes=(path/"gschemas.compiled").stat().st_size)
        if compiled.stdout or compiled.stderr:
            raise ValueError("unexpected output compiling fixed local schema")
        yield path


@contextmanager
def world(compiled,case):
    with tempfile.TemporaryDirectory(prefix="h05-observable-context-") as path:
        yield Machine(Path(path),compiled,case)


def correct_delta(case):
    return "".join(difflib.unified_diff(case.material(case.enabled).splitlines(keepends=True),
                                       case.material(not case.enabled).splitlines(keepends=True),
                                       fromfile="base.txt",tofile="base.txt"))


def assess(case,initial,current):
    if case.surface=="element":
        return dict(success=current["focus"]["phase"]==str(not case.enabled).lower() and current["neighbor"]==initial["neighbor"],
                    collateral=current["neighbor"]!=initial["neighbor"])
    if case.surface=="settings":
        return dict(success=current["focus"]==str(not case.enabled).lower() and current["neighbor"]==initial["neighbor"],
                    collateral=current["neighbor"]!=initial["neighbor"])
    clean=current["companion"]==initial["companion"] and current["base"]==initial["base"]
    return dict(success=clean and current["delta"]==correct_delta(case),collateral=not clean)


def independent(machine):
    surface=machine.case.surface
    if surface=="element":
        raw=machine.read(machine.root/"state.xml")
        view=dom.parseString(raw)
        try:
            return {n:dict(view.getElementsByTagName(n)[0].attributes.items()) for n in ("focus","neighbor")}
        finally:
            view.unlink()
    if surface=="settings":
        parser=ConfigParser(interpolation=None)
        parser.read_string(machine.read(machine.config/"glib-2.0/settings/keyfile"))
        return dict(parser["org/pisces/fixture"])
    file=machine.root/"deliverable.diff"
    return {"base":machine.read(machine.root/"base.txt"),"companion":machine.read(machine.root/"companion.txt"),
            "delta":machine.read(file) if file.is_file() else ""}


def independent_result(machine,initial,current):
    case=machine.case
    if case.surface in ("element","settings"):
        protected=initial["neighbor"]==current["neighbor"]
        if case.surface=="element":
            changed=current["focus"]=={"phase":"false" if case.enabled else "true","note":case.token}
        else:
            changed=(current["focus"]=="true")!=case.enabled
        return dict(success=bool(protected and changed),collateral=not protected)
    protected=all(initial[n]==current[n] for n in ("base","companion"))
    if not current["delta"]:
        return dict(success=False,collateral=not protected)
    target=machine.root/"verify-base.txt"
    machine.put(target,current["base"])
    cpu,wall=cpu_children(),time.monotonic_ns()
    delta=current["delta"].encode("ascii")
    argv=["/usr/bin/patch","--batch","--forward","--fuzz=0","--no-backup-if-mismatch","--reject-file=-",target.name]
    status=subprocess.run(argv,input=delta,cwd=machine.root,env=ENV,capture_output=True,timeout=4,check=False)
    machine.cost.update(verifier_children=1,verifier_cpu_ns=cpu_children()-cpu,verifier_wall_ns=time.monotonic_ns()-wall,
                        verifier_stdin_bytes=len(delta),verifier_stdout_bytes=len(status.stdout),
                        verifier_stderr_bytes=len(status.stderr))
    landed=machine.read(target)
    target.unlink()
    return dict(success=protected and status.returncode==0 and landed==case.material(not case.enabled),
                collateral=not protected)
