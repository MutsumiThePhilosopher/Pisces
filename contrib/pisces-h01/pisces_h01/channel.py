"""Single narrow per-block descriptor. Appends and optional operator-brokered public reads."""
import hashlib
import os
import struct
import socket

from .codec import Rejected, canonical, fields, number, parse, require, uid

# The isolated parent fixes this once, before launching any user code. A client
# can change its own wait, never the deadline enforced by the supervisor.
TOOL_SECONDS = "HEADLONG_H01_TOOL_SECONDS"
DEFAULT_TOOL_SECONDS = 15
MAX_TOOL_SECONDS = 90

MAX_REQUEST = 24 * 1024
# Single anonymous channel, same peer credentials. Long records have a
# complete length/digest and strictly numbered SOCK_SEQPACKET chunks.
BLOCK_FRAME = 8 * 1024**2
START = b"\0H01-multipart-1"
HEADER = struct.Struct("!I32s")
PART = struct.Struct("!cI")


def worker_seconds(default=DEFAULT_TOOL_SECONDS):
    """Client wait or outer worker fuse. Never used to authorize an action."""
    value = os.environ.get(TOOL_SECONDS)
    if value is None:
        return default
    require(0 < len(value) <= len(str(MAX_TOOL_SECONDS)) and value.isascii()
            and value.isdecimal() and not value.startswith("0"), "tool_seconds")
    return number(int(value), 1, MAX_TOOL_SECONDS, integer=True)


def packets(raw,limit=BLOCK_FRAME):
    require(0<len(raw)<=limit,"frame_size")
    if len(raw)<=MAX_REQUEST:
        yield raw
        return
    yield START+HEADER.pack(len(raw),hashlib.sha256(raw).digest())
    for offset in range(0,len(raw),MAX_REQUEST):
        yield PART.pack(b"\0",offset)+raw[offset:offset+MAX_REQUEST]


def decoder(start,limit):
    if not start.startswith(START):
        require(len(start)<=min(limit,MAX_REQUEST),"frame_size")
        return start
    require(len(start)==len(START)+HEADER.size,"frame_header")
    total,digest=HEADER.unpack_from(start,len(START))
    require(MAX_REQUEST<total<=limit,"frame_size")
    data=bytearray()
    while len(data)<total:
        packet=yield
        require(len(packet)==PART.size+min(MAX_REQUEST,total-len(data)) and
                PART.unpack_from(packet)==(b"\0",len(data)),"frame_chunk")
        data.extend(packet[PART.size:])
    require(hashlib.sha256(data).digest()==digest,"frame_digest")
    return bytes(data)


def send(sock,raw,limit=BLOCK_FRAME):
    for packet in packets(raw,limit):
        require(sock.send(packet)==len(packet),"short_packet")


def receive(sock,limit=BLOCK_FRAME):
    read=lambda: sock.recv(MAX_REQUEST+PART.size+1)
    stream=decoder(read(),limit)
    try:
        next(stream)
        while True:
            stream.send(read())
    except StopIteration as result:
        return result.value


async def receive_async(loop,sock,limit=BLOCK_FRAME):
    read=lambda: loop.sock_recv(sock,MAX_REQUEST+PART.size+1)
    stream=decoder(await read(),limit)
    try:
        next(stream)
        while True:
            stream.send(await read())
    except StopIteration as result:
        return result.value


def submit(row):
    raw = canonical(row).encode()
    require(len(raw) <= BLOCK_FRAME, "append_size")
    # No listening port, named socket, path or caller-chosen operation.
    with socket.socket(fileno=os.dup(int(os.environ["HEADLONG_H01_APPEND_FD"]))) as fd:
        require(fd.type == socket.SOCK_SEQPACKET, "append_transport")
        fd.settimeout(worker_seconds(10))
        send(fd,raw)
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
        # Privacy checks, transport and the receipt share the worker deadline.
        fd.settimeout(worker_seconds())
        fd.sendall(raw)
        obj = parse(fd.recv(web.MAX_RESPONSE+1), web.MAX_RESPONSE)
    if "refused" in obj:
        raise Rejected(obj["refused"])
    fields(obj,("web","id","remaining","block_remaining"))
    left=obj["remaining"]
    if left != web.UNLIMITED:
        left=number(left,0,web.MAX_READS-1,integer=True)
    block=number(obj["block_remaining"],0,1 if left==web.UNLIMITED else min(1,left),integer=True)
    return dict(web.result(obj["web"]), receipt=uid(obj["id"]),
                web_reads_left=left, block_reads_left=block)
