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


def request(data,views):
    if data["op"]!="plan" or len(views)>3 or len(data["read"])!=len(views):
        raise ValueError("only bound current generation requests are permitted")
    packet = dict(protocol=PROTOCOL,revision=data["revision"],limit=data["limit"],
                  prompt=data["prompt"],images=[])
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
    if not enabled(path):
        raise OSError("accelerator not attached")
    start = time.monotonic()
    line = request(data,views)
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
        while len(raw)<65536:
            if halt.is_set():
                raise InterruptedError
            if time.monotonic()-start>85.:
                raise TimeoutError
            if not select.select([peer],[],[],.15)[0]:
                continue
            part = peer.recv(4096)
            if not part:
                break
            raw.extend(part)
            if raw.endswith(b"\n"):
                break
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
                or len(value["answer"])>16000
                or not 0<value["tokens"][1]<=data["limit"]):
            raise ValueError("accelerator evidence mismatch")
    except (KeyError,IndexError,AttributeError,TypeError) as error:
        raise ValueError("invalid response from inference service") from error
    out["transport_s"] = round(time.monotonic()-start,4)
    out["transfer_bytes"] = len(line)
    return out
