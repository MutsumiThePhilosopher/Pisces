"""Private, opt-in connection to a short-lived inference service.

Only the current frozen language job crosses this boundary. The endpoint
has no method for acquiring tools or delivering events and no access to the
control protocol. The local visual memories remain available after the
accelerator is gone. Visual inputs are the exact reduced RGB fields whose
hashes were recorded at deliberation, not a new capture or the full desktop.
"""
import base64
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import select
import socket
import stat
import struct
import time
import zlib

from .conjecture import canonical,digest


PROTOCOL = "reduced-context/1"
LIMIT = 950000
SENSITIVE = re.compile(r"(?i)\b(?:rpa_|sk-)[a-z0-9_-]{12,}|-----BEGIN [A-Z ]*PRIVATE KEY|"
                       r"(?:password|密码|access.token|api.key|authorization)\s*[：=:]\s*\S+")


def enabled(path):
    if path is None:
        return False
    path = Path(path)
    try:
        obj = path.lstat()
    except FileNotFoundError:
        return False
    parent = path.parent.lstat()
    if (not stat.S_ISSOCK(obj.st_mode) or not stat.S_ISDIR(parent.st_mode)
            or any(s.st_mode&0o077 or s.st_uid!=os.getuid() for s in (parent,obj))):
        raise PermissionError("inference endpoint must be an owner-only local socket")
    return True


def allocation(path,at):
    """Read a private, read-only accelerator allocation at snapshot time (us).

    Only a live matching socket can supply a reading. A missing or expired
    meter says nothing about future funding, the CPU or the agent's lifetime.
    """
    try:
        if not enabled(path):
            return None
        peer = Path(path)
        meter = peer.with_name(peer.name+".lease.json")
        with os.fdopen(os.open(meter,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),"rb") as stream:
            obj = os.fstat(stream.fileno())
            if (not stat.S_ISREG(obj.st_mode) or obj.st_uid!=os.getuid()
                    or obj.st_mode&0o077 or not 0<obj.st_size<=1024):
                return None
            row = json.loads(stream.read(1025))
        bound = peer.lstat()
        if (not isinstance(row,dict) or row.get("schema")!="compute-lease/1"
                or row.get("socket")!=[bound.st_dev,bound.st_ino,bound.st_ctime_ns]
                or not enabled(peer)):
            return None
        start,end = row["start"],row["stop"]
        now = at/1e6
        if type(start)!=int or type(end)!=int or not 0<start<=now<end:
            return None
        amounts = [row[k] for k in ("limit","prior","reserved","hourly")]
        if any(type(v) not in (int,float) or not math.isfinite(v) for v in amounts):
            return None
        total,prior,hold,rate = amounts
        if not (prior>=0 and hold>0 and rate>0 and total>=prior+hold):
            return None
        return dict(范围="本批临时加速，美元。额度由出资方管理，未预留部分不保证续租。",
                    授权上限=total,先前各次保守计费=round(prior,6),本次预留上限=round(hold,6),
                    尚未预留=round(total-prior-hold,6),本卡每小时报价=rate,
                    本次租期上限剩余秒=round(end-now,1))
    except (OSError,ValueError,OverflowError,KeyError,TypeError,RecursionError):
        return None


def request(data,views):
    if data.get("middle") or "native" in data:
        raise ValueError("the legacy endpoint has no pinned middle service")
    if data["op"] not in ("plan","meaning") or len(views)>3 or len(data["read"])!=len(views):
        raise ValueError("only bound current generation requests are permitted")
    packet = dict(protocol=PROTOCOL,revision=data["revision"],limit=data["limit"],
                  prompt=data["prompt"],images=[])
    if "answer_schema" in data:
        from .decoding import format_binding
        if data["op"]!="plan" or SENSITIVE.search(data["answer_schema"]):
            raise ValueError("unbound answer format")
        format_binding(data["answer_schema"])
        packet["answer_schema"] = data["answer_schema"]
    if "seed" in data:
        if data["op"]!="plan" or type(data["seed"])!=int or not 0<=data["seed"]<2**52:
            raise ValueError("invalid sampling request")
        packet["seed"] = data["seed"]
    if data.get("thinking"):
        if (data["op"]!="plan" or type(data["thinking"])!=int
                or not 0<data["thinking"]<=4096):
            raise ValueError("invalid accelerator allowance")
        packet["thinking"] = data["thinking"]
    if data["op"]=="meaning":
        from .experience_meaning import QUERY,VERSION
        if data.get("neural") or len(views)!=1 or data["prompt"]!=QUERY or data["limit"]!=32:
            raise ValueError("only bound single-view prefill requests are permitted")
        packet["purpose"] = VERSION
    if data.get("neural"):
        from .daily_adapter import verify
        verify(data["neural"])
        packet["neural"] = data["neural"]
    if SENSITIVE.search(packet["prompt"]):
        raise ValueError("private input requires local handling")
    for ref,view in zip(data["read"],views):
        raw = base64.b64decode(view["rgb"],validate=True)
        w,h = view["shape"]
        if (len(raw)!=w*h*3 or w*h>200000 or sha256(raw).hexdigest()!=view["view"]
                or ref["desc"]["key"]!=view["key"]):
            raise ValueError("unbound visual input")
        packet["images"].append(dict(size=[w,h],hash=view["view"],
                                 field=base64.b64encode(zlib.compress(raw,5)).decode("ascii")))
    line = canonical(packet).encode()+b"\n"
    if len(line)>LIMIT:
        raise ValueError("reduce transfer size")
    return line


def exchange(path,data,views,halt):
    start = time.monotonic()
    line = request(data,views)
    timeout = 455. if data.get('thinking') or data['limit']>448 else 85.
    raw = transact(path,line,halt,timeout=timeout,limit=65536)
    return verify(raw,data,views,start,line)


def transact(path,line,halt,*,timeout,limit):
    """Single interruptible owner-only Unix request. Never resend a plan."""
    if not enabled(path):
        raise OSError("accelerator not attached")
    start = time.monotonic()
    if halt.is_set():
        raise InterruptedError
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as peer:
        peer.settimeout(3.)
        peer.connect(str(path))
        if struct.unpack("3i",peer.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))[1]!=os.getuid():
            raise PermissionError("unexpected provider")
        # A concurrent read-only check can occupy the provider. Wait for
        # space using the same interruptible wall budget as the response.
        peer.setblocking(False)
        pending = memoryview(line)
        while pending:
            if halt.is_set():
                raise InterruptedError
            if time.monotonic()-start>85.:
                raise TimeoutError
            if select.select([],[peer],[],.15)[1]:
                try:
                    sent = peer.send(pending)
                except BlockingIOError:
                    continue
                if not sent:
                    raise ConnectionError("inference channel closed")
                pending = pending[sent:]
        peer.settimeout(3.)
        peer.shutdown(socket.SHUT_WR)
        raw = bytearray()
        while len(raw)<limit:
            if halt.is_set():
                raise InterruptedError
            if time.monotonic()-start>timeout:
                raise TimeoutError
            if not select.select([peer],[],[],.15)[0]:
                continue
            part = peer.recv(4096)
            if not part:
                break
            raw.extend(part)
            if raw.endswith(b"\n"):
                break
    if len(raw)>limit or not raw.endswith(b"\n"):
        raise ValueError("incomplete accelerator response")
    return raw


def verify(raw,data,views,start,line):
    try:
        out = json.loads(raw)
        if out.get("error"):
            return dict(error="compute_unavailable",cost=None,route=PROTOCOL)
        value,service = out["value"],out["service"]
        if (out["route"]!=PROTOCOL or value["context"]!=digest(data["prompt"])
                or service["revision"]!=data["revision"] or service["embedding"]!="cuda:0"
                or service["parameter_devices"]!=["cuda:0"] or service["trainable"]!=0
                or value["input_device"]!="cuda:0" or value["output_device"]!="cuda:0"
                or value["pixels"]!=[v["view"] for v in views]
                or len(value["imprints"])!=len(views)
                or not all(re.fullmatch("[0-9a-f]{64}",x) for x in value["imprints"])
                or len(value["tokens"])!=2 or not 0<value["tokens"][0]<=8192+(data.get("thinking") or 0)+(3 if data.get("thinking") else 0)):
            raise ValueError("accelerator evidence mismatch")
        if "answer_schema" in data:
            from .decoding import format_binding
            if value.get("answer_format")!=format_binding(data["answer_schema"]):
                raise ValueError("unexpected answer format")
        if data["op"]=="plan":
            offset = value.get("answer_start",0)
            if (type(offset)!=int or not 0<=offset<=value["tokens"][1]
                    or (offset==value["tokens"][1] and value["answer"])):
                raise ValueError("invalid answer span")
        if "seed" in data:
            from .decoding import profile
            if value.get("sampling")!=profile(data["seed"],bool(data.get("thinking"))):
                raise ValueError("unexpected sampling profile")
        if data["op"]=="meaning":
            from .experience_meaning import TARGET
            if (value.get("target")!=TARGET or value["tokens"][1]!=0 or "answer" in value
                    or len(base64.b64decode(value["meaning"],validate=True))!=5120):
                raise ValueError("accelerator observation mismatch")
        elif data.get("thinking"):
            from .deliberation import check
            if (not check(value.get("deliberation"),data["thinking"]) or "meaning" in value
                    or len(value["answer"])>16000 or not 0<value["tokens"][1]<=data["limit"]):
                raise ValueError("unbound deliberation")
            info = value["deliberation"]
            extra = value["tokens"][0]-info["input"]-info["generated"]-int(not info["closed"])
            if not 0<=extra<=2:
                raise ValueError("unbound continuation length")
        elif (len(value["answer"])>16000 or not 0<value["tokens"][1]<=data["limit"]
              or "meaning" in value):
            raise ValueError("accelerator generation mismatch")
    except (KeyError,IndexError,AttributeError,TypeError) as error:
        raise ValueError("invalid response from inference service") from error
    out["transport_s"] = round(time.monotonic()-start,4)
    out["transfer_bytes"] = len(line)
    return out
