"""Opt-in desktop hardware bridge. Only synthetic, explicitly scoped research.

The existing Gateway/Broker owns action admission, status and receipts.
The live device is not a source of authority, and this file is not a scheduler.
A production device must be a dedicated, isolated worker and receive a
separate operator policy; no host shell or real identity is enabled here.
"""
from __future__ import annotations
import asyncio
import json
from dataclasses import dataclass
from threading import Lock

from ..codec import canonical, hashed, Rejected, require
from .inbox import Observation
from .actions import Result
from .journal import uuid4
from .providers.deep_wire import TOOLS

KIND="desktop_io"
SENSOR="desktop.sensor"
OBSERVATION_UNAVAILABLE="desktop observation unavailable"
DELIVERY_UNCONFIRMED="desktop delivery unconfirmed"
DEFINITION=("Operate an operator-enabled synthetic text desktop. First observe; "
            "then open/focus/close or send text/key using that observed generation, focus_epoch and screen revision.",
            "request", "JSON string: op=observe|open|focus|close|input. Observe has no other fields; "
            "open uses app; focus/close use window; input uses window,revision and exactly one key or text. "
            "All mutations require generation and focus_epoch. Observe afterward; sent is not proof of effect.")


def enable_protocol():
    """Call at controlled process start, before any model transcript. Default unchanged."""
    require(KIND not in TOOLS,"desktop_protocol_already_enabled")
    TOOLS[KIND]=DEFINITION


def disable_protocol():
    """Only for offline fixture teardown; never hot-toggle a running provider."""
    TOOLS.pop(KIND,None)


@dataclass(frozen=True)
class Permit:
    grant: str
    thread: str
    apps: tuple[str,...]


def confirmed_cursor(journal, generation):
    """Resume from the committed sensor frontier for this worker generation."""
    prefix = f"d.{generation}."
    cursor = 0
    for row in journal.items("inbox").values():
        entry = row.data["observation"]
        segment = entry["segment"]
        if (entry["source"] != SENSOR or entry["domain"] != "synthetic"
                or entry["phase"] != "final"
                or entry["coverage"] not in ("sample", "missing") or not segment.startswith(prefix)):
            continue
        sequence = segment[len(prefix):]
        if sequence.isascii() and sequence.isdecimal():
            cursor = max(cursor, int(sequence))
    return cursor


class DesktopBridge:
    def __init__(self, gateway, device, permit, *, guard, projector, interval=.12):
        require(gateway.grant.purpose=="synthetic" and gateway.grant.id==permit.grant,
                "desktop_synthetic_scope")
        require(bool(permit.apps) and len(set(permit.apps))==len(permit.apps)
                and all(type(x) is str and x for x in permit.apps),"desktop_app_scope")
        gateway.j.get("thread",permit.thread,required=True)
        require(not any(row.data["state"]=="unknown" and row.data.get("capability")==KIND
                        and row.data["grant"]==permit.grant and row.data["thread"]==permit.thread
                        for row in gateway.j.items("action").values()),"desktop_delivery_unresolved")
        state=device.observe()
        require(set(state["applications"])<=set(permit.apps)
                and all(w["app"] in permit.apps for w in state["windows"]),"desktop_app_scope")
        self.g,self.device,self.permit,self.guard=gateway,device,permit,guard
        self.project=projector
        self.interval=interval
        self.generation=state["generation"]
        self.cursor=confirmed_cursor(gateway.j, self.generation)
        require(self.cursor <= state["sequence"], "desktop_cursor_regressed")
        self.outage_segment="d.unavailable."+uuid4()
        self.task=None
        self.fault=None
        self.closed=False
        self.revoked=False
        self.late_receipts=set()

    def _in_scope(self,unit=None):
        return (not self.closed and not self.revoked
                and self.g.grant.id==self.permit.grant and self.g.grant.purpose=="synthetic"
                and not self.g.draining
                and (unit is None or unit["grant"]==self.permit.grant
                    and unit["thread"]==self.permit.thread and unit["role"]=="monolith"
                    and set(unit["manifest"]["domains"])=={"synthetic"}))

    def permitted(self,unit=None):
        if not self.guard():
            self.revoked=True
        return self._in_scope(unit)

    def observed_authority(self):
        """Report the current guard without altering the dispatch latch."""
        if not self._in_scope():
            return False
        try:
            return bool(self.guard())
        except Exception:
            return None

    def allowed(self,unit=None):
        return self.permitted(unit) and self.fault is None

    def observe_device(self,**kwargs):
        try:
            return self.device.observe(**kwargs)
        except (OSError,RuntimeError,ValueError):
            # A read-side failure provides no evidence of the current screen.
            return None

    def start(self):
        require(self.task is None,"desktop_sensor_started")
        self.task=asyncio.create_task(self._poll())

    async def stop(self):
        self.closed=True
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task,return_exceptions=True)
        if self.late_receipts:
            await asyncio.gather(*self.late_receipts,return_exceptions=True)
        # Supervisor owns device lifetime. It can close the process group.

    async def _poll(self):
        try:
            while not self.closed:
                if self.allowed():
                    await self.sample()
                if self.fault in (OBSERVATION_UNAVAILABLE,DELIVERY_UNCONFIRMED):
                    if self.permitted():
                        content=canonical(dict(kind="unavailable",reason=self.fault,last_sequence=self.cursor))
                        await self.g.inbox.receive(Observation(SENSOR,self.outage_segment,1,
                            self.g.j.clock(),content,"synthetic",threads=(self.permit.thread,),coverage="missing"))
                    return
                await asyncio.sleep(self.interval)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # A failed/uncertain native journal admission is local for the device;
            # never adopt an unconfirmed cursor or silently retry it.
            self.fault=type(exc).__name__

    async def sample(self):
        if not self.allowed():
            return []
        obs=await asyncio.to_thread(self.observe_device,since=self.cursor)
        if not self.allowed():
            return []
        if obs is None:
            self.fault=OBSERVATION_UNAVAILABLE
            return []
        seq=obs["sequence"]
        if seq==self.cursor:
            return []
        records=[]
        if obs["gap"]:
            records.append((seq,{"kind":"gap","generation":obs["generation"],"sequence":seq}))
        else:
            # Focus is a desktop-wide transition, independent of window redraws.
            # Contents of background windows require a subsequent selected read.
            windows={}
            focus=None
            for e in obs["events"]:
                if e["kind"]=="focus":
                    focus=e
                elif e["kind"] in ("screen","open","close","open_error"):
                    windows[e.get("window") or e.get("app")]=e
            events=list(windows.values())
            if focus is not None:
                events.append(focus)
            for e in sorted(events,key=lambda e:e["seq"]):
                record={
                    "kind":e["kind"],"generation":obs["generation"],"sequence":e["seq"],
                    "window":e.get("window"),"revision":e.get("revision"),
                    "changed_rows":len(e.get("changed_rows",[])),"exited":e.get("exited"),
                    "untrusted_application_text":True}
                if e["kind"]=="focus":
                    record["focus_epoch"]=obs["focus_epoch"]
                event_time=e.get("time_monotonic_ns")
                if type(event_time) is int and event_time>=0:
                    # Preserve the worker clock at full precision, separately from receipt time.
                    record["time_monotonic_ns"]=str(event_time)
                records.append((e["seq"],record))
        ids=[]
        for n,data in records:
            if not self.allowed():
                return ids
            record=Observation(SENSOR,f"d.{obs['generation']}.{n}",1,self.g.j.clock(),
                               canonical(data),"synthetic",threads=(self.permit.thread,),
                               coverage="missing" if data["kind"]=="gap" else "sample")
            ids.append(await self.g.inbox.receive(record))
        self.cursor=seq
        return ids

    async def dispatch(self,unit,value,*,check):
        if not self.permitted(unit):
            return Result(125,stderr="desktop scope disabled or revoked").raw()
        if self.fault:
            reason=self.fault if self.fault in (OBSERVATION_UNAVAILABLE,DELIVERY_UNCONFIRMED) else "desktop disabled"
            return Result(125,stderr=reason).raw()
        try:
            req=json.loads(value)
            if not isinstance(req,dict):
                raise ValueError("object_required")
            op=req.get("op")
            base={"op","generation","focus_epoch"}
            exact={"observe":{"op"},"open":base|{"app"},"focus":base|{"window"},
                   "close":base|{"window"}}
            if op=="input":
                keys=set(req)
                allowed=base|{"window","revision"}
                if keys not in (allowed|{"key"},allowed|{"text"}):
                    raise ValueError("input_shape")
            elif op not in exact or set(req)!=exact[op]:
                raise ValueError("operation_shape")
        except (ValueError,KeyError,TypeError):
            return Result(125,stderr="desktop refused invalid or stale operation").raw()

        state=await asyncio.to_thread(self.observe_device)
        check(unit)
        if not self.allowed(unit):
            return Result(125,stderr="desktop scope revoked").raw()
        if state is None:
            self.fault=OBSERVATION_UNAVAILABLE
            return Result(125,stderr=self.fault).raw()
        if op=="observe":
            # Expose only operator-authorized launch labels.
            state=dict(state,applications=[x for x in state["applications"] if x in self.permit.apps])
            return Result(0,stdout=canonical(self.project(state))).raw()
        if req["generation"]!=state["generation"] or req["focus_epoch"]!=state["focus_epoch"]:
            return Result(125,stderr="stale_desktop").raw()
        if op=="open" and req["app"] not in self.permit.apps:
            return Result(125,stderr="application not permitted").raw()
        return await self.mutate(unit,req,check)

    async def mutate(self,unit,req,check):
        lock=Lock()
        issued=cancelled=False

        def before_send():
            nonlocal issued
            # Check authority after acquiring the client's transport lock.
            check(unit)
            require(self.allowed(unit),"desktop_scope_revoked")
            with lock:
                require(not cancelled,"action_stale")
                issued=True

        task=asyncio.create_task(asyncio.to_thread(self.device_mutation,req,before_send))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            with lock:
                cancelled=True
                dispatched=issued
            result=None
            if task.done() and not task.cancelled():
                if task.exception() is None:
                    result=task.result()
            else:
                # The driver still owns the pipe; never cancel/read it twice.
                task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
            raise MutationInterrupted(dispatched,result,task) from None

    def retain_receipt(self,broker,ident,unit,worker):
        async def reconcile():
            try:
                raw=await asyncio.wait_for(asyncio.shield(worker),timeout=2)
            except Exception:
                return  # A missing or ambiguous worker reply keeps the action unknown.
            entry=broker.j.get("action",ident)
            if (raw.get("rc")!=0 or not entry or entry.data["state"]!="unknown"
                    or entry.data.get("reason")!="unconfirmed_desktop_input"
                    or (broker.j.epoch,broker.j.grant)!=(unit["epoch"],unit["grant"])):
                return
            # This settles the original transport receipt only. The stopped
            # owner stays faulted, and application effects still require a readback.
            await broker.record(ident,"finished",event="reconciled",rc=raw["rc"],
                                result=hashed(raw),reason="late_desktop_delivery_receipt",
                                ended=broker.j.clock())

        task=asyncio.create_task(reconcile())
        self.late_receipts.add(task)

        def finished(done):
            self.late_receipts.discard(done)
            if not done.cancelled() and (error:=done.exception()) is not None:
                done.get_loop().call_exception_handler({
                    "message":"Late desktop receipt could not be recorded",
                    "error_type":type(error).__name__,
                })

        task.add_done_callback(finished)

    def device_mutation(self,req,before_send):
        op=req["op"]
        observed=dict(generation=req["generation"],focus_epoch=req["focus_epoch"],before_send=before_send)
        try:
            if op=="open":
                result={"window":self.device.open(req["app"],**observed),"status":"opened"}
            elif op=="focus":
                self.device.switch(req["window"],**observed)
                result={"status":"focused"}
            elif op=="close":
                self.device.close_window(req["window"],**observed)
                result={"status":"closed"}
            else:
                payload={k:v for k,v in req.items() if k!="op"}
                result=self.device.input(**payload,before_send=before_send)
                if result["status"]=="unknown":
                    raise DeliveryUnknown()
            return Result(0,stdout=canonical(result)).raw()
        except Rejected as exc:
            if str(exc)=="desktop_scope_revoked":
                return Result(125,stderr="desktop scope revoked").raw()
            raise
        except (ValueError,KeyError,TypeError):
            return Result(125,stderr="desktop refused invalid or stale operation").raw()


class DeliveryUnknown(Exception):
    pass


class MutationInterrupted(asyncio.CancelledError):
    def __init__(self,dispatched,result,worker):
        super().__init__()
        self.dispatched=dispatched
        self.result=result
        self.worker=worker


async def record_result(broker,ident,raw):
    await broker.record(ident,"finished" if raw["rc"]==0 else "failed",rc=raw["rc"],
                        result=hashed(raw),ended=broker.j.clock())


async def execute(launch,unit,item,ident):
    """Called after native Broker.propose. No second action ledger."""
    broker=launch.host.broker
    bridge=getattr(launch.host,"desktop_bridge",None)
    try:
        broker.check(unit)
        await broker.record(ident,"running",capability=KIND,attempts=1,started=broker.j.clock())
        await broker.validate_evidence(unit)
        broker.check(unit)
    except Rejected:
        await broker.record(ident,"cancelled",reason="action_stale",ended=broker.j.clock())
        raise
    try:
        if bridge is None:
            raw=Result(125,stderr="desktop capability disabled").raw()
        else:
            raw=await bridge.dispatch(unit,item["value"],check=broker.check)
    except MutationInterrupted as exc:
        if exc.result is not None:
            await record_result(broker,ident,exc.result)
        elif exc.dispatched:
            bridge.fault=DELIVERY_UNCONFIRMED
            await broker.record(ident,"unknown",reason="unconfirmed_desktop_input",ended=broker.j.clock())
            bridge.retain_receipt(broker,ident,unit,exc.worker)
        else:
            await broker.record(ident,"cancelled",reason="desktop_dispatch_interrupted",ended=broker.j.clock())
        raise
    except asyncio.CancelledError:
        # The preflight observation was interrupted before the worker was issued a mutation.
        await broker.record(ident,"cancelled",reason="desktop_observation_interrupted",ended=broker.j.clock())
        raise
    except Rejected:
        await broker.record(ident,"cancelled",reason="action_stale",ended=broker.j.clock())
        raise
    except DeliveryUnknown:
        bridge.fault=DELIVERY_UNCONFIRMED
        await broker.record(ident,"unknown",reason="unconfirmed_desktop_input",ended=broker.j.clock())
        raise Rejected("desktop_delivery_unknown")
    except Exception:
        # Once dispatch entered, an unexpected exception may follow an effect.
        if bridge is not None:
            bridge.fault=DELIVERY_UNCONFIRMED
        await broker.record(ident,"unknown",reason="unconfirmed_desktop_worker",ended=broker.j.clock())
        raise Rejected("desktop_delivery_unknown")
    await record_result(broker,ident,raw)
    return raw
