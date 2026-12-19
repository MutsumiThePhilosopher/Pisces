"""Single narrow per-block descriptor. Appends and optional operator-brokered public reads."""
import os
import socket

from .codec import Rejected, canonical, fields, number, parse, require, uid

MAX_REQUEST = 24 * 1024


def submit(row):
    raw = canonical(row).encode()
    require(len(raw) <= MAX_REQUEST, "append_size")
    # No listening port, named socket, path or caller-chosen operation.
    with socket.socket(fileno=os.dup(int(os.environ["HEADLONG_H01_APPEND_FD"]))) as fd:
        require(fd.type == socket.SOCK_SEQPACKET, "append_transport")
        fd.settimeout(10)
        fd.sendall(raw)
        result = parse(fd.recv(512))
    if "refused" in result:
        raise Rejected(result["refused"])
    return uid(result["id"])


def read_public(req):
    from . import public_read as web
    raw = canonical({"type": "public.read", "request": web.validate(req)}).encode()
    require(len(raw) <= 2048, "read_size")
    with socket.socket(fileno=os.dup(int(os.environ["HEADLONG_H01_APPEND_FD"]))) as fd:
        require(fd.type == socket.SOCK_SEQPACKET, "read_transport")
        fd.settimeout(10)
        fd.sendall(raw)
        obj = parse(fd.recv(web.MAX_RESPONSE+1), web.MAX_RESPONSE)
    if "refused" in obj:
        raise Rejected(obj["refused"])
    fields(obj,("web","id","remaining","block_remaining"))
    left=number(obj["remaining"],0,web.MAX_READS-1,integer=True)
    block=number(obj["block_remaining"],0,min(1,left),integer=True)
    return dict(web.result(obj["web"]), receipt=uid(obj["id"]),
                web_reads_left=left, block_reads_left=block)
