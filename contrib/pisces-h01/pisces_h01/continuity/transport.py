"""Bounded local v2 relay. No addressable service, no environment authority in generated Bash."""
from __future__ import annotations

import array
import asyncio
import contextlib
import fcntl
import os
from pathlib import Path
import socket
import sys

from ..codec import Fault, Rejected, canonical, fields, name, one, parse, require, uid
from ..native_model import system_text
from .. import meter
from . import FRAME
from .journal import integer, uuid4
from .ledger import usage

RELAY_FD = "HEADLONG_H01_RELAY"
CHUNK = 48*1024
MAX = meter.OUTER_FRAME
OPS = ("gap", "model", "proposal", "unparsed", "execute", "reply", "note", "claim", "complete", "background", "recap")
ROOT = ("protocol", "id", "op", "size")


def pair():
    return socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)


def sendbody(peer, data):
    for start in range(0, len(data), CHUNK):
        block = data[start:start+CHUNK]
        require(peer.send(block) == len(block), "frame_short")


def take(peer, size):
    remaining = integer(size, 1, MAX)
    result = bytearray()
    while remaining:
        packet = peer.recv(CHUNK+1)
        require(len(packet) == min(remaining, CHUNK), "frame_size")
        remaining -= len(packet)
        result.extend(packet)
    return parse(bytes(result), MAX)


def request(op, data):
    """Send a private return channel for *this* call; no reader races even during recap."""
    raw = canonical(data).encode()
    ident = uuid4()
    query = canonical(dict(protocol=FRAME, id=ident, op=one(op, OPS),
                           size=integer(len(raw), 1, MAX))).encode()
    a, b = pair()
    with socket.socket(fileno=os.dup(int(os.environ[RELAY_FD]))) as conn, a, b:
        require(conn.type == socket.SOCK_SEQPACKET, "transport")
        handles = array.array("i", [b.fileno()])
        conn.settimeout(3)
        require(conn.sendmsg([query], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, handles)]) ==
                len(query), "relay_header")
        b.close()
        a.settimeout(10800)
        sendbody(a, raw)
        ack = fields(parse(a.recv(1025), 1024), ROOT)
        require(ack["protocol"] == FRAME and ack["id"] == ident and ack["op"] == op, "routing")
        result = fields(take(a, ack["size"]), ("status", "payload"))
        if result["status"] == "refused":
            raise Rejected(name(result["payload"]))
        require(result["status"] == "ok" and isinstance(result["payload"], dict), "response")
        return result["payload"]


def native_exchange(args):
    """Called only by bin/llm's adapter. Never accept a role from a prompt."""
    raw = sys.stdin.buffer.read(MAX+1)
    invocation = dict(model=name(args[1]), role=os.environ.get("HEADLONG_H01_ROLE"),
                      prompt=dict(system=system_text(args,maximum=meter.FIELD), messages=parse(raw, MAX),
                                  max_output=integer(int(args[3]), 1, 2**20)))
    result = request("model", invocation)
    if result.get("boundary") == "notes_read_only":
        require(result == dict(role="notes", boundary="notes_read_only")
                and invocation["role"] == "notes", "invalid_boundary")
        return  # Empty note output leaves the current file untouched.
    if result.get("boundary") == "unconfirmed_recap":
        require(result == dict(role="recap", boundary="unconfirmed_recap")
                and invocation["role"] == "recap", "invalid_boundary")
        return  # No output, provider request, placeholder summary or usage entry.
    if result.get("boundary")=="drain_before_admission":
        require(result==dict(role="monolith",boundary="drain_before_admission")
                and invocation["role"]=="monolith" and os.getenv("LLM_USAGE_FILE"),
                "invalid_boundary")
        return  # No ledger record for an invocation that was never submitted.
    limited = "boundary" in result
    fields(result, ("boundary" if limited else "response", "request", "usage",
                    "effective", "elapsed_ms", "role"), ("outputs",) if result.get("boundary")=="tool_observed" else ())
    require(invocation["role"] == result["role"], "response_role")
    if limited:
        require(result["boundary"] in ("output_limit","proposal_rejected","tool_observed","tool_final") and result["role"]=="monolith"
                and os.getenv("LLM_USAGE_FILE") and result["usage"],"invalid_boundary")
    else:
        require(isinstance(result["response"], str) and
                0 < len(result["response"].encode()) <= meter.OUTPUT_FRAME, "response_role")
    if os.getenv("LLM_USAGE_FILE"):
        record = dict(usage(result["usage"]) or {}, h01_request=uid(result["request"]),
                      h01_request_ms=integer(result["elapsed_ms"]))
        if result["effective"]:
            record["h01_effort"] = name(result["effective"])
        if limited:
            record["h01_boundary"]=result["boundary"]
            if result["boundary"]=="tool_observed":
                ids=result["outputs"]
                require(type(ids) is list and 1<=len(ids)<=4 and len(set(ids))==len(ids),"output_pins")
                record["h01_outputs"]=[uid(x) for x in ids]
        Path(os.environ["LLM_USAGE_FILE"]).write_text(canonical(record)+"\n")
    if not limited:
        print(result["response"])


def native_hook(args):
    op = one(args[0], OPS)
    size = meter.INPUT_FRAME if op=="background" else meter.OUTPUT_FRAME if op in ("proposal","reply","note","recap") else 16384
    body = sys.stdin.buffer.read(size+1)
    require(len(body) <= size, "hook_size")
    payload = body.decode()
    if op=="background":
        require(payload.endswith("\0"), "renderer_incomplete")
        payload = payload[:-1].split("\0")
    result = request(op, dict(args=args[1:], body=payload))
    if result.get("stop"):
        sys.exit(78)


def answer(peer, hdr, status, payload):
    raw = canonical(dict(status=status, payload=payload)).encode()
    head = canonical(dict(hdr, size=integer(len(raw), 1, MAX))).encode()
    require(peer.send(head) == len(head), "short_response")
    sendbody(peer, raw)


class Relay:
    """Exactly one event-loop reader owns an inherited, slice-scoped ingress."""
    def __init__(self, handler, *, queue=4):
        self.handler = handler
        self.capacity = integer(queue, 1, 16)
        self.host, client = pair()
        self.host.setblocking(False)
        with client:
            self.fd = fcntl.fcntl(client.fileno(), fcntl.F_DUPFD_CLOEXEC, 96)
        self.errors, self.pending, self.used = [], set(), set()
        self.closed = False

    def __enter__(self):
        self.loop = asyncio.get_running_loop()
        self.loop.add_reader(self.host, self._read)
        return self

    def _read(self):
        channels = []
        try:
            try:
                data, anc, flags, _ = self.host.recvmsg(1025, socket.CMSG_SPACE(4),
                                                         socket.MSG_CMSG_CLOEXEC)
            except BlockingIOError:
                return
            for level, kind, value in anc:
                if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                    v = array.array("i")
                    v.frombytes(value)
                    channels.extend(v)
            require(len(channels)==1 and not flags & (socket.MSG_CTRUNC | socket.MSG_TRUNC),
                    "return_channel")
            hdr = fields(parse(data, 1024), ROOT)
            require(hdr["protocol"] == FRAME and uid(hdr["id"]) not in self.used
                    and len(self.used) < 2048 and len(self.pending)<self.capacity, "relay_full")
            one(hdr["op"], OPS)
            integer(hdr["size"], 1, MAX)
            peer = socket.socket(fileno=channels[0])
            channels.clear()
            if peer.family != socket.AF_UNIX or peer.type != socket.SOCK_SEQPACKET:
                peer.close()
                raise Rejected("return_channel")
            self.used.add(hdr["id"])
            task = self.loop.create_task(self._serve(peer, hdr))
            self.pending.add(task)
            task.add_done_callback(self.pending.discard)
        except Exception:
            self.errors.append("bad_frame")
        finally:
            for fd in channels:
                os.close(fd)

    async def _serve(self, peer, hdr):
        with peer:
            peer.settimeout(3)
            try:
                data = await asyncio.to_thread(take, peer, hdr["size"])
                response = await self.handler(hdr["op"], data)
                require(not self.closed, "stopped")
                status = "ok"
            except (Fault, Rejected) as exc:
                response, status = str(exc), "refused"
                self.errors.append(response)
            except Exception as exc:
                response, status = "operator_failure", "refused"
                self.errors.append(type(exc).__name__)
            with contextlib.suppress(OSError, Rejected):
                await asyncio.to_thread(answer, peer, hdr, status, response)

    def __exit__(self, *exc):
        self.closed = True
        self.loop.remove_reader(self.host)
        self.host.close()
        os.close(self.fd)
        for t in self.pending:
            t.cancel()

    async def joined(self):
        return await asyncio.gather(*self.pending, return_exceptions=True)
