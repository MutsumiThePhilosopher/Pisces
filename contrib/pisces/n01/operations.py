"""One bounded effects slot. A keyboard needs a separate desktop grant.

The owner commits the effect ID and execution right. This worker only sees
immutable state, authorized tool parameters and a fixed installation path.
It cannot modify the ledger. Replies return via the owner's single terminal.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path,PurePosixPath
import subprocess
import sys
import time

from . import activities as a,physiology,pointer
from .conjecture import canonical,digest
from .intent import write_private
from .trajectory import stamp


LOCAL = {"find","measure","inspect","note","revise"}
REMOTE = {"list","read","look"}
GRAPHICAL = {"look","mouse"}
WRITES = {"note","revise"}
MODULE = "bounded-tools/1"


def public_scope(bridge):
    if not bridge:
        return None
    if bridge.is_symlink() or not bridge.is_file():
        raise ValueError("unknown or redirected bridge")
    s = bridge.stat()
    if s.st_uid!=os.getuid() or s.st_mode&0o077 or s.st_size>65536:
        raise PermissionError("bridge must be a private, user-owned program")
    return sha256(bridge.read_bytes()).hexdigest()


def allowed(bridge,desktop_pointer=False,desktop_input=False):
    if desktop_input:
        if not desktop_pointer or not bridge:
            raise ValueError("desktop input requires a dedicated display")
        return sorted(GRAPHICAL|{"keys"})
    if desktop_pointer and not bridge:
        raise ValueError("pointer access requires a dedicated bridge")
    return sorted(LOCAL|(GRAPHICAL if desktop_pointer else REMOTE if bridge else set()))


def path(name):
    if (type(name)!=str or len(name)>320 or name.startswith("/") or
            any(not c.isprintable() or c=="\\" for c in name)
            or any(part==".." or part.startswith(".") for part in PurePosixPath(name).parts)):
        raise ValueError("需要获准资料中的相对路径")
    return str(PurePosixPath(name))


def validate(tool,data):
    if tool=="keys":
        from .desktop_input import events_ok
        if set(data)!={"events"}:
            raise ValueError("expected a desktop input sequence")
        return events_ok(data["events"])
    if tool=="mouse":
        return pointer.validate(data)
    if tool not in a.SCHEMA:
        raise ValueError("无执行权限")
    extra = set(data)-a.SCHEMA[tool][1].keys()
    if extra:
        raise ValueError(tool+" 没有参数 "+a.clean(sorted(extra)[0],25))
    if tool in ("inspect","revise","listen") and type(data.get("ref"))!=str:
        raise ValueError("缺少引用 ref")
    if tool=="find":
        if type(data.get("query",""))!=str or len(data.get("query",""))>180:
            raise ValueError("query 必须是检索词")
        limit = data.get("limit",4)
        if type(limit)!=int or not 1<=limit<=6:
            raise ValueError("limit 范围是1至6")
    if tool in ("list","read"):
        address = path(data.get("path","."))
        if tool=="read" and address==".":
            raise ValueError("请输入要读的文件名")
        offset = data.get("offset",0)
        if type(offset)!=int or not 0<=offset<=100000:
            raise ValueError("offset 需要有效的字符偏移量")
    if tool in ("inspect","look") and "box" in data:
        v = data["box"]
        if (type(v)!=list or len(v)!=4 or any(type(i)!=int or not 0<=i<=8192 for i in v)
                or min(v[2:])<1):
            raise ValueError("box 需要原图像素的 [左,上,宽,高]")
    if tool in WRITES:
        for key,n in (("title",128),("text",1300),("kind",96)):
            v = data.get(key,"")
            if type(v)!=str or len(v)>n:
                raise ValueError(key+" 需要"+str(n)+"字以内的文本")
        if not data.get("text","").strip():
            raise ValueError("缺少笔记正文 text")


def readable(event,history=None,now=None):
    if event.speaker in (a.INNER,a.ACTOR):
        from .reappraisal import retained
        body = json.loads(event.content)
        recorded = {k:body["request"][k] for k in ("question","finding","idea","goal","next","tool")
                    if body["request"].get(k) and
                    (history is None or retained(history,event.uid,k,now))}
        if recorded:
            return canonical(dict(at=body["produced"],recorded=recorded,activity=body["activity"]))
        return None
    if event.speaker=="perception/1":
        body = json.loads(event.content)
        if body["kind"]=="transcript" and body["text"]:
            return canonical(dict(tentative=body["text"],closed=body["final"],heard=body["captured"]))
        return None
    if event.speaker not in (a.REPORT,a.MEMORY,"visible-ledger/1","private-reader/v1",
                              a.SOURCE,"external-observation/1",a.CONTROL,a.LANGUAGE):
        return None
    body = json.loads(event.content)
    if event.speaker=="visible-ledger/1":
        e = body["event"]
        if (e["kind"]=="note" and e["value"].get("withdrawn")) or e["at"]>int(time.time()):
            return None
        return canonical(dict(source=e["source"],value=e["value"]))
    if event.speaker==a.REPORT:
        return canonical(dict(tool=body["tool"],status=body["status"],result=body["result"]))
    if event.speaker==a.MEMORY:
        return canonical(dict(provisional=True,title=body["title"],text=body["text"]))
    if event.speaker=="external-observation/1":
        return canonical(dict(external=body["observed"],prediction=body["predicted_change"],
                              revision=body["revision_nats"],gap=body["gap"]))
    if event.speaker=="private-reader/v1":
        return canonical(dict(earlier_source=body["kind"],data=body.get("data")))
    if event.speaker==a.LANGUAGE:
        if not body.get("status") and not body.get("device"):
            return None
        return canonical(dict(status=body.get("status"),device=body.get("device")))
    return canonical(body)


def find(history,args,now):
    words = args.get("query","").strip().casefold().split()
    limit = args.get("limit",4)
    matches = []
    for item in reversed(history.events):
        if history.available(item.uid,now) is None:
            continue
        material = readable(item,history,now)
        if material is None or item.speaker==a.REPORT and json.loads(item.content)["tool"]=="find":
            continue
        if any(word not in material.casefold() for word in words):
            continue
        matches.append(dict(ref=item.uid,when=item.happened,source=item.speaker,
                            text=a.clean(material,370),partial=len(material)>370))
        if len(matches)==limit:
            break
    return dict(matches=matches,history_through=history.version,queried=now)


def note_file(root,key):
    return root/"writings"/(digest(key)+".json")


def note_body(order):
    return dict(effect=order["id"],proposal=order["proposal"],params=order["args"],
                sources=order["refs"],origin="model",status="provisional")


def confirm_note(root,order):
    dst = note_file(root,order["id"])
    if dst.is_symlink() or dst.parent.is_symlink() or not dst.exists():
        return None
    if dst.stat().st_size>24000:
        raise ValueError("unexpected document")
    raw = dst.read_bytes()
    if raw!=canonical(note_body(order)).encode():
        raise ValueError("document identity changed")
    return dict(written=True,seal=sha256(raw).hexdigest(),reference="note:"+order["id"])


def bridge_call(bridge,order):
    if public_scope(bridge)!=order["scope"]:
        raise PermissionError("adapter changed")
    spec = dict(tool=order["tool"],args=order["args"],id=order["id"])
    if order["tool"] in ("mouse","keys"):
        spec.update(anchor=order["anchor"])
    data = canonical(spec)
    before = time.monotonic()
    proc = subprocess.run([sys.executable,"-I","-B",str(bridge)],input=data.encode(),
                          capture_output=True,timeout=27,check=False,
                          env={k:os.environ[k] for k in ("HOME","PATH","LANG") if k in os.environ})
    if proc.returncode or len(proc.stdout)>8400000:
        raise OSError("device bridge unavailable")
    reply = json.loads(proc.stdout)
    if not isinstance(reply,dict) or reply.get("id")!=order["id"]:
        raise ValueError("different effect")
    if reply.get("status")!="ok":
        code = reply.get("reason")
        status = "unknown" if order["tool"] in ("mouse","keys") and reply.get("status")!="failed" else "failed"
        return status,dict(reason=code if code in ("unavailable","not_granted","no_file","out_of_range",
             "no_screen","invalid_scope","not_directory","source_changed","target_changed","navigation_only",
             "device_unconfirmed","pointer_busy","focus_changed","keyboard_scope","input_timeout","key_unavailable") else "unavailable"),None
    result = reply["result"]
    if type(result)!=dict or len(canonical(result).encode())>18000:
        raise ValueError("unexpected tool content")
    picture = reply.get("picture")
    if order["tool"] in GRAPHICAL|{"keys"}:
        if not picture:
            raise ValueError("missing view")
        if not isinstance(picture,dict) or len(picture.get("rgb",""))>8200000:
            raise ValueError("unbounded response")
    elif picture:
        raise ValueError("unexpected pixels")
    return "confirmed",dict(result,transport_s=round(time.monotonic()-before,4)),picture


def execute(root,bridge,order,history,view,desktop_pointer=False,desktop_input=False):
    cost = physiology.Cost.start()
    began = stamp()
    tool,params = order["tool"],order["args"]
    status,info,picture = "confirmed",{},None
    try:
        validate(tool,params)
        if tool not in allowed(bridge,desktop_pointer,desktop_input):
            raise PermissionError("tool unavailable")
        if tool in REMOTE|GRAPHICAL|{"keys"}:
            status,info,picture = bridge_call(bridge,order)
        elif tool=="find":
            info = find(history,params,began)
        elif tool=="measure":
            info = dict(utc=time.strftime("%Y-%m-%d %H:%M:%S UTC",time.gmtime()),
                        readings=physiology.encoded(physiology.resources(root)),tools=allowed(bridge,desktop_pointer))
        elif tool=="inspect":
            if not view:
                raise ValueError("not a view")
            info,picture = view
        elif tool in WRITES:
            dst = note_file(root,order["id"])
            dst.parent.mkdir(exist_ok=True,mode=0o700)
            if dst.parent.is_symlink():
                raise PermissionError("external destination")
            if not dst.exists():
                write_private(dst,note_body(order))
                fd = os.open(dst.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            info = confirm_note(root,order)
            if info is None:
                raise ValueError("unconfirmed new document")
        else:
            raise PermissionError("tool unavailable")
    except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError) as ex:
        status = "unknown" if tool in WRITES or tool in ("mouse","keys") else "failed"
        info = dict(reason=type(ex).__name__)
    return dict(effect=order["id"],tool=tool,status=status,result=info,picture=picture,
                actual_start=began,actual_end=stamp(),cost=cost.until_now().__dict__,source=MODULE)


class Slot:
    """Only this executor can release a device or file operation."""
    def __init__(self,root,bridge,desktop_pointer=False,desktop_input=False):
        self.root,self.bridge = root,bridge
        self.desktop_pointer = desktop_pointer
        self.desktop_input = desktop_input
        self.tools = allowed(bridge,desktop_pointer,desktop_input)
        self.scope = public_scope(bridge)
        self.pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix="pisces-effect")
        self.pending = None
        self.listening = None

    def submit(self,order,history,view):
        if self.pending or self.listening or order["scope"]!=self.scope:
            raise ValueError("unavailable execution right")
        if order["tool"]=="listen" and "listen" in self.tools:
            from .av_listen import Request
            self.listening = Request(order,view)
            return
        self.pending = self.pool.submit(execute,self.root,self.bridge,order,history,view,self.desktop_pointer,self.desktop_input)

    def take(self):
        if self.listening:
            result = self.listening.take()
            if result:
                self.listening = None
            return result
        if self.pending is None or not self.pending.done():
            return None
        future,self.pending = self.pending,None
        return future.result()

    def close(self):
        self.pool.shutdown(wait=True)
        if self.listening:
            self.listening.take(closed=True)
        return self.take()
