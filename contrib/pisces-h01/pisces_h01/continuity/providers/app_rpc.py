"""Multiplex the official stdio protocol. There is no general RPC facility for a model."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

from ...codec import Fault, Rejected, canonical, fields, hashed, name, one, parse, require
from ...codex_rpc import ALLOWED_ITEMS, category

METHODS = ("initialize", "initialized", "model/list", "config/read", "mcpServerStatus/list",
           "experimentalFeature/list","thread/start","thread/resume","turn/start","turn/steer",
           "turn/interrupt")
PROGRESS = {"item/agentMessage/delta":"content", "item/reasoning/textDelta":"reasoning",
            "item/reasoning/summaryTextDelta":"reasoning", "item/plan/delta":"content"}
MAX_FRAME = 1024*1024
MAX_UNIT = 8*MAX_FRAME


@dataclass
class Waiter:
    method: str
    future: asyncio.Future


class AppRPC:
    """One event-loop reader. ACKs, terminal events and progress have separate identities."""
    def __init__(self, process):
        self.proc = process
        self.serial = 0
        self.waiters = {}
        self.write = asyncio.Lock()
        self.reader = asyncio.create_task(self._reader())
        self.events = None
        self.thread = self.turn = self.broken = None
        self.remaining = MAX_UNIT
        self.foreign = 0
        self.finished = set()
        self.closed = False
        self.observed = set()
        self.compactions = set()
        self.incoming = 0

    async def send(self, method, params, *, check=None, dispatch=None):
        one(method, METHODS)
        want = method!="initialized"
        future = asyncio.get_running_loop().create_future()
        async with self.write:
            require(not self.broken and not self.closed and len(self.waiters)<8, "rpc_offline")
            data = dict(method=method,params=params)
            if want:
                self.serial += 1
                data["id"] = self.serial
                self.waiters[self.serial] = Waiter(method,future)
            raw = (canonical(data)+"\n").encode()
            require(len(raw)<=MAX_FRAME, "rpc_size")
            try:
                if check:
                    check()
                self.proc.stdin.write(raw)
                if dispatch:
                    await dispatch(hashed(data))
                await self.proc.stdin.drain()
            except BaseException:
                if want and not future.done():
                    future.cancel()
                raise
        if not want:
            return {}
        try:
            return await asyncio.wait_for(asyncio.shield(future),30)
        except BaseException:
            if not future.done():
                future.cancel()
            raise

    def attach(self, thread):
        require(self.events is None and thread not in self.compactions,"session_rebuild")
        self.thread = name(thread,160)
        self.turn = None
        self.events = asyncio.Queue(256)
        self.observed.clear()
        self.remaining = MAX_UNIT

    def release(self):
        if self.turn:
            self.finished.add((self.thread,self.turn))
        self.events = self.turn = self.thread = None
        self.remaining = MAX_UNIT

    def _reply(self, frame):
        fields(frame, ("id",), ("result","error","jsonrpc"))
        ident = frame["id"]
        require(type(ident) is int and ident in self.waiters and
                (("error" in frame) != ("result" in frame)), "rpc_correlation")
        pending = self.waiters.pop(ident)
        f = pending.future
        if f.done():
            return
        if "error" in frame:
            f.set_exception(Rejected(category(frame["error"])))
        else:
            result = frame["result"]
            if type(result) is not dict:
                f.set_exception(Fault("rpc_result"))
                raise Fault("rpc_result")
            if pending.method=="turn/start":
                try:
                    self.turn = name(result["turn"]["id"],160)
                    require((self.thread,self.turn) not in self.finished,"reused_turn")
                except Exception:
                    f.set_exception(Fault("rpc_turn"))
                    raise Fault("rpc_turn") from None
            f.set_result(result)

    def _notice(self, frame):
        method = frame.get("method")
        require(type(method) is str and "id" not in frame, "unexpected_server_request")
        p = frame.get("params",{})
        require(isinstance(p,dict),"rpc_params")
        if method in ("model/rerouted","account/updated","thread/goal/updated",
                      "thread/permissions/updated","mcpServerStatus/updated"):
            raise Rejected("unexpected_capability")
        tid = p.get("threadId")
        turn = p.get("turnId") or (p.get("turn") or {}).get("id")
        if method=="thread/compacted" or (p.get("item") or {}).get("type")=="contextCompaction":
            if tid:
                self.compactions.add(name(tid,160))
        if tid is not None and tid!=self.thread:
            self.foreign+=1
            return
        if self.events is None or (tid,turn) in self.finished:
            return
        if method!="error" and (tid!=self.thread or not turn):
            return
        if self.turn and turn is not None and turn!=self.turn:
            self.foreign+=1
            return
        if method in PROGRESS:
            delta = p.get("delta")
            if type(delta) is not str or not delta.strip():
                return
            fingerprint = hashed([method,tid,turn,p.get("itemId"),p.get("contentIndex"),
                                  p.get("summaryIndex"),p.get("sequenceNumber"),delta])
            if fingerprint in self.observed:
                return
            require(len(self.observed)<40000,"too_many_frames")
            self.observed.add(fingerprint)
            # No provider reasoning text is stored or put into pending events.
            payload = {"kind":PROGRESS[method],"bytes":len(delta.encode())}
        elif method in ("item/started","item/completed"):
            item = p["item"]
            typ = item["type"]
            require(typ in (*ALLOWED_ITEMS,"contextCompaction"),"unexpected_item")
            if method=="item/completed" and typ=="agentMessage":
                payload = dict(text=item["text"], item=name(item["id"],160))
            else:
                return
        elif method=="thread/tokenUsage/updated":
            payload = p["tokenUsage"]
        elif method=="error":
            payload = dict(retry=p.get("willRetry") is True, category=category(p.get("error")))
        elif method=="turn/completed":
            payload = dict(status=p["turn"]["status"])
        else:
            return
        self.events.put_nowait((tid,turn,method,payload))

    async def _reader(self):
        try:
            while True:
                raw = await self.proc.stdout.readline()
                self.remaining -= len(raw)
                require(0<len(raw)<=MAX_FRAME and raw.endswith(b"\n") and self.remaining>=0,
                        "rpc_eof_or_size")
                frame = parse(raw,MAX_FRAME)
                self.incoming+=1
                if "method" in frame:
                    self._notice(frame)
                else:
                    self._reply(frame)
        except (asyncio.CancelledError,Exception) as exc:
            self.broken = str(exc) if isinstance(exc,Rejected) else "rpc_lost"
            for item in self.waiters.values():
                if not item.future.done():
                    item.future.set_exception(Fault(self.broken))
            self.waiters.clear()
            if self.events is not None and not self.events.full():
                self.events.put_nowait(None)

    async def event(self):
        while not self.broken or not self.events.empty():
            row = await self.events.get()
            if not row:
                break
            tid,turn,method,data = row
            if method=="error" or (tid,turn)==(self.thread,self.turn):
                return method,data
            self.foreign+=1
        raise Fault("transport_lost")

    async def close(self):
        if self.closed:
            return
        self.closed = True
        if self.proc.returncode is None:
            try:
                self.proc.terminate()
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(self.proc.wait(),1)
        except TimeoutError:
            self.proc.kill()
            await self.proc.wait()
        self.reader.cancel()
        await asyncio.gather(self.reader,return_exceptions=True)
