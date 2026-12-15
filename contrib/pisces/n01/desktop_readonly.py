"""Optional read-only tool endpoint for a dedicated graphical session.

The operator supplies a private mapping of eligible relative paths to
file digests. The model gets no path or tool name from that mapping until
it asks. No general filesystem, shell, clipboard or input service.
"""
import base64
from hashlib import sha256
import json
import os
from pathlib import Path,PurePosixPath
import stat
import struct
import subprocess
import time
import zlib

if __package__:
    from .passive_source import Refresh,metadata
    from .x_foreground import window_sensor,window_at


def local_file(base,name):
    key = PurePosixPath(name)
    if key.is_absolute() or not key.parts or any(p.startswith(".") for p in key.parts):
        raise ValueError("invalid_scope")
    current = base
    for part in key.parts:
        current = current/part
        if current.is_symlink():
            raise ValueError("invalid_scope")
    if not current.is_file():
        raise ValueError("no_file")
    return current


def document(root,permitted,tool,args):
    if set(args)-({"path","offset"} if tool=="read" else {"path"}):
        raise ValueError("invalid_scope")
    name = str(PurePosixPath(args.get("path",".")))
    if tool=="list":
        items = set()
        for allowed in permitted:
            try:
                local_file(root,allowed)
                relative = PurePosixPath(allowed).relative_to(name)
            except ValueError:
                continue
            if relative.parts:
                items.add(relative.parts[0]+("/" if len(relative.parts)>1 else ""))
        if name!="." and not items:
            raise ValueError("not_directory")
        return dict(path=name,permitted_only=True,entries=sorted(items)[:50])
    if name not in permitted:
        raise ValueError("not_granted")
    p = local_file(root,name)
    fd = os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,"rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size>100000:
            raise ValueError("invalid_scope")
        raw = f.read(100001)
    content = sha256(raw).hexdigest()
    if permitted[name]!=content:
        raise ValueError("source_changed")
    offset = args.get("offset",0)
    body = raw.decode("utf-8")
    if type(offset)!=int or not 0<=offset<=len(body):
        raise ValueError("out_of_range")
    return dict(path=name,source=content,offset=offset,total=len(body),text=body[offset:offset+1050],
                more=offset+1050<len(body),observed=time.time())


def view(args,*,foreground=False):
    """Use the same root capture as the continuous stream, without its pointer layer.

    On a composited display xwd may omit shadows that are present in
    XGetImage. That would turn even a still screen into an apparent change.
    """
    if set(args)-{"box"}:
        raise ValueError("invalid_scope")
    source = Refresh()
    try:
        sensor = window_sensor(source,True) if foreground else None
        prior = sensor.sample() if sensor else None
        raw = source.grab()
        captured = time.time()
        active = window_at(sensor,prior,captured) if sensor else None
    finally:
        source.close()
    w,height,unit,stride,start = metadata(raw)
    x,y,width,rows = args.get("box",[0,0,w,height])
    if (not all(type(t)==int for t in (x,y,width,rows)) or x<0 or y<0 or min(width,rows)<1
            or x+width>w or y+rows>height or width*rows>2000000):
        raise ValueError("out_of_range")
    field = bytearray(3*width*rows)
    for n in range(rows):
        a = start+stride*(y+n)+unit*x
        pixels = raw[a:a+width*unit]
        out = n*3*width
        for channel in range(3):
            field[out+channel:out+3*width:3] = pixels[2-channel::unit]
    block = dict(shape=[width,rows],seal=sha256(field).hexdigest(),
                 rgb=base64.b64encode(zlib.compress(field,2)).decode("ascii"))
    result = dict(shape=[w,height],box=[x,y,width,rows],observed=captured,
                  current_at_capture=True,raster_source="x-root/v1")
    if foreground:
        result["foreground"] = active
    return result,block


def handle(spec,root,permitted):
    reply = dict(id=spec.get("id"))
    try:
        tool = spec["tool"]
        args = spec["args"]
        if tool in ("list","read"):
            reply["result"] = document(Path(root),permitted,tool,args)
        elif tool=="look":
            reply["result"],reply["picture"] = view(args)
        else:
            raise ValueError("not_granted")
        reply["status"] = "ok"
    except (OSError,TypeError,ValueError,subprocess.SubprocessError,KeyError,struct.error) as e:
        codes = {"invalid_scope","no_file","out_of_range","not_granted",
                 "no_screen","not_directory","source_changed"}
        reply.update(status="failed",reason=str(e) if str(e) in codes else "unavailable")
    return reply
