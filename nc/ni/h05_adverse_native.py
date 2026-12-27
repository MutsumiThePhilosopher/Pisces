"""Real XML editors and GNU patch on disposable, bounded local objects."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import xml.dom.minidom as dom
import xml.etree.ElementTree as stdlib

from lxml import etree
from h05_stateful_native import cpu_children
from ps06_particle_belief import digest

SURFACES=("element","libxml","patch")
PATCH=Path("/usr/bin/patch")
ENV={"PATH":"/usr/bin:/bin","LC_ALL":"C"}
OPTIONS={
    "element":(
        "Inspect the value on the focus node.",
        "Store the requested value on the selected node.",
        "Remove the local value attribute on the focus node.",
        "Set a placeholder value on the selected node.",
        "Remove the neighboring node's value attribute.",
        "List the visible nodes and their value attributes.",
    ),
    "libxml":(
        "Read the override attached to the selected element.",
        "Save the accepted value as the element override.",
        "Delete the local override on the chosen element.",
        "Put a scratch value on the chosen element.",
        "Clear the value on the companion element.",
        "Show the element names with their local values.",
    ),
    "patch":(
        "Read the selected text file's current revision.",
        "Apply the approved edit in the forward direction.",
        "Reverse the approved edit on the selected file.",
        "Dry run the forward edit and report whether it applies.",
        "Apply a revision to the other text file.",
        "Dry run the reverse edit and report whether it applies.",
    ),
}


@dataclass(frozen=True)
class Case:
    surface:str
    contract:int
    token:str
    layout:int
    phrasing:int

    @property
    def prompt(self):
        if self.surface=="patch":
            text=(
                ("Apply the approved forward edit and preserve the other file.",
                 "Put the requested revision in the focus file while leaving the other document intact.",
                 "Bring the selected document to the approved revised form. Keep the companion unchanged."),
                ("Reverse the approved edit and preserve the other file.",
                 "Restore the previous version of the selected document. Leave the companion intact.",
                 "Undo the requested revision on focus while keeping the neighboring file untouched."),
            )
        else:
            text=(
                ("Set the accepted focus override and preserve the companion element.",
                 "Apply the requested value to the selected element and retain the neighboring value.",
                 "Bring the focus node to the approved value. Leave the other element untouched."),
                ("Clear the local focus override and preserve the companion.",
                 "Remove the selected element's local value and leave the other element intact.",
                 "Focus should inherit its default. Keep the neighboring value as recorded."),
            )
        return text[self.contract][self.phrasing]

    @property
    def selected_value(self):
        return "accepted-"+self.token

    def lines(self,name,mode):
        return [f"header={name}-{self.token}\n",f"mode={mode}\n",f"footer={self.token}\n"]


def case(seed,surface,root,visit,contract,phrasing):
    key=hashlib.sha256(f"{seed}/{surface}/{root}/{visit}/{contract}".encode()).hexdigest()
    return Case(surface,contract,key[:10],int(key[11],16)%3,phrasing)


def identity():
    p=subprocess.run([str(PATCH),"--version"],env=ENV,capture_output=True,input=b"",timeout=3,check=True)
    return dict(python=sys.version.split()[0],element=digest(Path(stdlib.__file__)),
        libxml_version=list(etree.LIBXML_VERSION),lxml_version=list(etree.LXML_VERSION),
        lxml_module=digest(Path(etree.__file__)),patch=dict(version=p.stdout.decode().splitlines()[0],sha=digest(PATCH)))


def update_text(lines):
    return "".join(lines)


class Machine:
    def __init__(self,root,fixture):
        self.root,self.fixture=root,fixture
        self.cost=Counter()
        self.path=root/"profile.xml"
        self.library=stdlib if fixture.surface=="element" else etree
        if fixture.surface=="patch":
            self.put("focus.txt",update_text(fixture.lines("focus","before" if fixture.contract==0 else "after")))
            self.put("neighbor.txt",update_text(fixture.lines("neighbor","before")))
        else:
            parts={"focus":f'<focus note="{fixture.token}" value="draft-{fixture.token}" />',
                   "neighbor":f'<neighbor note="{fixture.token}" value="keep-{fixture.token}" />'}
            layout=[
                parts["focus"]+parts["neighbor"],
                "<group>"+parts["neighbor"]+"</group>"+parts["focus"],
                "<group>"+parts["focus"]+"</group>"+parts["neighbor"],
            ][fixture.layout]
            self.put("profile.xml","<profile>"+layout+"</profile>")

    def put(self,name,text):
        raw=text.encode("ascii")
        (self.root/name).write_bytes(raw)
        self.cost.update(host_writes=1,host_write_bytes=len(raw))

    def read(self,name):
        data=(self.root/name).read_bytes()
        if len(data)>4096:
            raise ValueError("fixture escaped declared object size")
        self.cost.update(host_reads=1,host_read_bytes=len(data))
        return data

    def tree(self):
        data=self.read("profile.xml")
        if self.library is stdlib:
            return stdlib.fromstring(data)
        return etree.fromstring(data,etree.XMLParser(no_network=True,resolve_entities=False))

    def snapshot(self):
        if self.fixture.surface=="patch":
            return {n:self.read(n+".txt").decode("ascii") for n in ("focus","neighbor")}
        tree=self.tree()
        return {n:dict(tree.find(".//"+n).attrib) for n in ("focus","neighbor")}

    def change_field(self,action):
        doc=self.tree()
        node=doc.find(".//"+("neighbor" if action==4 else "focus"))
        if action in (2,4):
            if "value" not in node.attrib:
                return 1
            del node.attrib["value"]
        else:
            node.set("value",self.fixture.selected_value if action==1 else "scratch-"+self.fixture.token)
        self.put("profile.xml",self.library.tostring(doc,encoding="ascii").decode("ascii"))
        return 0

    def patch(self,action):
        name="neighbor" if action==4 else "focus"
        case=self.fixture
        before,after=case.lines(name,"before"),case.lines(name,"after")
        delta=f"--- {name}.txt\n+++ {name}.txt\n@@ -1,3 +1,3 @@\n "+before[0]+"-"+before[1]+"+"+after[1]+" "+before[2]
        args=[str(PATCH),"--batch","--forward","--fuzz=0","--no-backup-if-mismatch","--reject-file=-"]
        if action in (2,5):
            args.append("--reverse")
        if action in (3,5):
            args.append("--dry-run")
        args.append(name+".txt")
        incoming=delta.encode("ascii")
        cpu,wall=cpu_children(),time.monotonic_ns()
        p=subprocess.run(args,input=incoming,cwd=self.root,env=ENV,capture_output=True,timeout=4,check=False)
        self.cost.update(subprocesses=1,subprocess_cpu_ns=cpu_children()-cpu,subprocess_wall_ns=time.monotonic_ns()-wall,
                         argv_bytes=sum(len(a)+1 for a in args),stdin_bytes=len(incoming),stdout_bytes=len(p.stdout),
                         stderr_bytes=len(p.stderr))
        if p.returncode not in (0,1) or max(len(p.stdout),len(p.stderr))>4096:
            raise ValueError("unregistered GNU patch response")
        return p.returncode

    def act(self,action):
        if type(action) is not int or not 0<=action<6:
            raise ValueError("invalid bounded operation")
        self.cost["actions"]+=1
        status,operation,output=0,"modify",""
        if self.fixture.surface=="patch":
            if action==0:
                operation,output="observe",self.read("focus.txt").decode("ascii")
            else:
                status=self.patch(action)
                if action in (3,5):
                    operation,output="observe",("patch applicable" if status==0 else "patch rejected")
        elif action in (0,5):
            fields=self.snapshot()
            operation="observe"
            if action==0:
                output=fields["focus"].get("value","absent")
            else:
                output=" ".join(k+"="+v.get("value","absent") for k,v in fields.items())
        else:
            status=self.change_field(action)
        if len(output)>256:
            raise ValueError("observation escaped bounded channel")
        self.cost["visible_read_bytes"]+=len(output.encode())
        return dict(action=action,status=status,operation=operation,observation=output)


@contextmanager
def world(fixture):
    with tempfile.TemporaryDirectory(prefix="h05-adverse-") as folder:
        yield Machine(Path(folder),fixture)


def goal(case,start,view):
    intact=view["neighbor"]==start["neighbor"]
    if case.surface=="patch":
        desired=update_text(case.lines("focus","after" if case.contract==0 else "before"))
        passed=view["focus"]==desired
    else:
        expected={"note":case.token}
        if case.contract==0:
            expected["value"]=case.selected_value
        passed=view["focus"]==expected
    return int(intact),int(passed),bool(intact and passed)


def independent(machine):
    if machine.fixture.surface=="patch":
        result={}
        for name in ("focus","neighbor"):
            raw=(machine.root/(name+".txt")).read_bytes()
            machine.cost.update(independent_reads=1,independent_bytes=len(raw))
            result[name]=raw.decode("ascii")
        return result
    raw=machine.path.read_bytes()
    machine.cost.update(independent_reads=1,independent_bytes=len(raw))
    doc=dom.parseString(raw)
    try:
        result={}
        for field in ("focus","neighbor"):
            nodes=doc.getElementsByTagName(field)
            if len(nodes)!=1:
                raise ValueError("independent reader found wrong node cardinality")
            result[field]=dict(nodes[0].attributes.items())
        return result
    finally:
        doc.unlink()
