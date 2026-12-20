"""Anonymous stdio handoff for an explicitly bounded Headlong model trial.

The lab is networkless. Each bin/llm reservation can use exactly one inherited
descriptor. There is no credential, provider URL, listener or user-selected
path. Never expose a descriptor to a generated Bash block.
"""
from __future__ import annotations

from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import re
import selectors
import socket
import sys
import threading
import time

from . import budget, limits
from .codec import (Fault, Rejected, canonical, fields, hashed, number, one, parse, require, uid)
from .codex_rpc import ACTIVE_EFFORTS, native_prompt, native_reply
from .diagnostic import usage

KEY = "HEADLONG_H01_MODEL_FDS"
CALLS = 6
SECONDS = 270
OUTPUT = limits.ORDINARY_OUTPUT
UNAVAILABLE = ("network", "worker_timeout", "output_limit", "idle_timeout", "window_deadline")
STOPS = ("window_margin","operator_pause","operator_stop")
SIMULATED = "gpt-offline-terra"
LIMIT = 131072
PHASES = ("bootstrap", "dispatch", "presentation", "reply", "accounting", "verification",
          "projection", "uncategorized")
FAILURES = ("provider_failed", "native_error", "missing_receipt", "no_local_reply", "call_pending",
            "drain_timeout", "ledger", "chat_boundary", "not_stopped", "projection", "fixture_feedback",
            "mismatch", "limits", "termination_required", "provider_interrupted", "control_denied",
            "AssertionError", "TimeoutExpired", "execution", "controller_error")
COUNTS = ("reserved", "ledger", "presentations", "shell_blocks", "bad_exits", "errors",
          "messages", "local_replies", "deliveries", "dispatcher", "paused", "selected_errors",
          "sensitive_drops", "limited", "actions", "idle", "proposals", "registered")


def failure_report(obj):
    """Fixed enums and bounded counts only. No raw child stderr or upstream exception strings."""
    fields(obj, ("phase", "category", *COUNTS))
    require(obj["phase"] in PHASES and obj["category"] in FAILURES, "controller_report")
    for k in COUNTS:
        number(obj[k], -1, 100000, integer=True)
    return obj


def task_hint(prompt):
    """Diagnostic only. This classification never grants or selects a capability."""
    if limits.private_shell(prompt["system"]):
        return "monolith"
    if prompt["system"].startswith("Private person notes v2."):
        return "notes"
    if "Respond to the latest message using the available protocol." in prompt["system"]:
        return "responder"
    if "You are the AI agent whose life log" in prompt["system"] or prompt["system"].startswith("Trajectory rollup v2.") :
        return "recap"
    if "Check before you answer:" in prompt["system"]:
        return "responder"
    if prompt["system"].startswith("You are running in shellm, the Bash loop for Headlong's Monolith."):
        return "monolith"
    if ("Choose ONE function for this wakeup" in prompt["messages"][0]["content"]
            and prompt["system"].startswith("You are running in shellm")):
        return "monolith"
    if "Output the rewritten notes." in prompt["messages"][0]["content"]:
        return "notes"
    return "auxiliary"


def model(label):
    require(type(label) is str and re.fullmatch(r"gpt-[a-z0-9.-]{1,48}", label), "model")
    return label


def decode(obj, limit, *, operator=False, shared=False, span=None):
    # The model provides text only. The operator adds a closed, typed pair
    # after the client has returned, never as part of its requested schema.
    fields(obj, ("response", "usage"), ("observed",) if operator else ())
    reply = native_reply({"response": obj["response"]}, limit, shared=shared)
    counts = usage(obj["usage"])
    require("in_tok" in counts and 0 < counts.get("out_tok", 0) <= limit, "usage")
    result=dict(response=reply, usage=counts)
    if "observed" in obj:
        meta=fields(obj["observed"],("effort","request_ms"))
        maximum = limits.SHARED_METER_MS if shared else 270000
        if span is not None:
            require(shared and operator, "window_clock")
            maximum = number(span,1,limits.WINDOW_SECONDS,integer=True)*1000
        result["observed"]=dict(effort=one(meta["effort"],ACTIVE_EFFORTS),
                                request_ms=number(meta["request_ms"],0,maximum,integer=True))
    return result


def system_text(args, *, maximum=65536):
    system = ""
    if "--system-prompt-file" in args:
        path = Path(args[args.index("--system-prompt-file")+1])
        require(path.parent.name.startswith("llm-adapter.") and not path.is_symlink(), "prompt_file")
        with path.open("rb") as f:
            raw=f.read(maximum+1)
            require(len(raw)<=maximum,"message_text")
            system=raw.decode()
    return system


def exchange(args, index, *, capacity=CALLS, shared=False, timeout=limits.WORKER_SECONDS, end_ms=None):
    handles = [int(x) for x in os.environ[KEY].split(",")]
    require(0 <= index < len(handles) == len(set(handles)) == capacity <= 180, "reservation")
    system = system_text(args)
    messages = parse(sys.stdin.buffer.read(LIMIT+1), LIMIT)
    prompt = native_prompt(dict(system=system, messages=messages, max_output=int(args[3])), shared=shared)
    request = dict(index=index, model=model(args[1]), prompt=prompt)
    raw = canonical(request).encode()
    with socket.socket(fileno=os.dup(handles[index])) as fd:
        require(fd.type == socket.SOCK_SEQPACKET, "model_transport")
        wait = timeout if shared and limits.private_shell(system) else limits.WORKER_SECONDS
        span = None
        if end_ms is not None and shared and limits.private_shell(system):
            span = limits.span(end_ms,time.monotonic())
        fd.settimeout(max(1,span-10) if span else limits.adapter_seconds(wait)-5)
        require(fd.send(raw) == len(raw), "short_request")
        reply = decode(parse(fd.recv(32769), 32768), prompt["max_output"],operator=True, shared=shared,span=span)
    if os.getenv("LLM_USAGE_FILE"):
        usage_record=dict(reply["usage"])
        if "observed" in reply:
            usage_record.update(h01_effort=reply["observed"]["effort"],
                                h01_request_ms=reply["observed"]["request_ms"])
        Path(os.environ["LLM_USAGE_FILE"]).write_text(canonical(usage_record)+"\n")
    print(reply["response"])


def validate_request(obj, pin, seen, *, capacity=CALLS, shared=False):
    fields(obj, ("index", "model", "prompt"))
    number(capacity, 1, 180, integer=True)
    index = number(obj["index"], 0, capacity-1, integer=True)
    require(model(obj["model"]) == pin and index not in seen and len(seen) < capacity, "turn_denied")
    native_prompt(obj["prompt"], shared=shared)
    return index


def boundary(control,run):
    """Ask the existing trusted relay before reserving the next adapter slot.

    The last unspent socket is free to carry this preflight. An intervening
    responder can use only earlier actual model slots. The gate never spends
    one and never shares a reader with an active adapter.
    """
    cap = budget.snapshot(control.directory)
    require(cap and cap["mode"]=="private_session" and not cap["paused"],"private_session")
    index = cap["calls_used"]
    if index == 0:
        return True
    if cap["expired"] or not cap["calls_remaining"]:
        return False
    handles = [int(x) for x in os.environ[KEY].split(",")]
    require(len(handles)==len(set(handles))==cap["calls_limit"]<=180,"reservation")
    with socket.socket(fileno=os.dup(handles[-1])) as fd:
        require(fd.type==socket.SOCK_SEQPACKET,"model_transport")
        fd.settimeout(SECONDS+45)
        fd.sendall(canonical(dict(gap=uid(run),index=index)).encode())
        reply=fields(parse(fd.recv(4097),4096),("gate",))
        return one(reply["gate"],("continue","interrupted",*STOPS))=="continue"


class Relay:
    """One bounded control thread for the adapter transport. No cognitive state."""

    def __init__(self, native, control, label, *, allow_outage=False, public_reads=0, session_calls=None):
        self.n, self.c, self.pin = native, control, model(label)
        self.stack = ExitStack()
        self.requests = []
        self.allow_outage = allow_outage
        self.capacity = CALLS
        self.shared = session_calls is not None
        if session_calls is not None:
            require(native.name=="pisces" and control.cfg["identity_scope"]=="single_user"
                    and not control.cfg["external_delivery_enabled"] and allow_outage, "session_scope")
            self.capacity = number(session_calls, 1, 180, integer=True)
        from .public_read import MAX_READS
        self.reads = number(public_reads, 0, MAX_READS, integer=True)
        if self.reads:
            require(native.name == "pisces" and control.cfg["identity_scope"] == "single_user"
                    and not control.cfg["external_delivery_enabled"], "read_scope")
        self.interrupted = []
        self.cut = None
        self.gaps = set()
        self.failure = None
        # Only this thread may use the operator's framed stdin/stdout. A
        # registered, trusted responder boundary can use it between frames.
        self.after_reply = None
        self.check_prompt = None
        self.inline = None
        self.stop = threading.Event()

    def __enter__(self):
        try:
            self.server = []
            handles = []
            for _ in range(self.capacity + self.reads):
                one, two = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
                self.server.append(self.stack.enter_context(one))
                with two:
                    # Keep provider channels away from Bash script fd 255.
                    fd = fcntl.fcntl(two.fileno(), fcntl.F_DUPFD_CLOEXEC, 320 if self.capacity>CALLS else 96)
                    self.stack.callback(os.close, fd)
                    handles.append(fd)
            # Only the running relay owns these descriptors. A later native
            # helper (e.g. chat send after FINAL) must not inherit closed or
            # recycled provider and public-read descriptors.
            self.stack.callback(setattr,self.n,"lab_fds",self.n.lab_fds)
            self.n.lab_fds += tuple(handles)
            require(KEY not in self.n.env,"unexpected_handles")
            self.stack.callback(self.n.env.pop,KEY,None)
            self.n.env[KEY] = ",".join(str(fd) for fd in handles[:self.capacity])
            if self.reads:
                from .public_read import KEY as PUBLIC
                require(PUBLIC not in self.n.env,"unexpected_handles")
                self.stack.callback(self.n.env.pop,PUBLIC,None)
                self.n.env[PUBLIC] = ",".join(str(fd) for fd in handles[self.capacity:])
            self.thread = threading.Thread(target=self.process, daemon=True)
            self.thread.start()
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(4)
        self.stack.close()
        if not exc[0]:
            require(not self.thread.is_alive() and self.failure is None, "provider_interrupted")

    def process(self):
        seen = set()
        try:
            with selectors.DefaultSelector() as selector:
                for index, conn in enumerate(self.server):
                    selector.register(conn, selectors.EVENT_READ, index)
                while not self.stop.is_set():
                    ready=selector.select(.1)
                    callback=self.after_reply
                    if callback is not None:
                        callback()
                    for entry, _ in ready:
                        conn = entry.fileobj
                        obj = parse(conn.recv(LIMIT+1024), LIMIT+1024)
                        cap = budget.snapshot(self.c.directory)
                        if "gap" in obj:
                            fields(obj,("gap","index"))
                            index=number(obj["index"],1,self.capacity-1,integer=True)
                            require(self.shared and not self.cut and not self.interrupted and
                                    entry.data==self.capacity-1 and index==len(self.requests)==cap["calls_used"] and
                                    self.after_reply is None and
                                    index not in self.gaps and not cap["paused"],"gap_order")
                            self.gaps.add(index)
                            print(canonical(dict(gap=uid(obj["gap"]),index=index)),flush=True)
                            answer=parse(sys.stdin.buffer.readline(16385),16384)
                            if answer.get("gate")=="reply":
                                require(self.inline is not None,"no_inline_grant")
                                self.inline.start(answer,conn,index,obj["gap"])
                                continue
                            fields(answer,("gate",))
                            decision=one(answer["gate"],("continue",*STOPS))
                            if decision!="continue":
                                self.cut=decision
                            conn.sendall(canonical(answer).encode())
                            continue
                        require(not self.cut,"window_closed")
                        selector.unregister(conn)
                        if entry.data >= self.capacity:
                            from . import public_read as web
                            fields(obj, ("index", "request"))
                            require(obj["index"] == entry.data-self.capacity and cap["calls_used"] > 0
                                    and not cap["paused"] and not cap["expired"], "control_denied")
                            web.validate(obj["request"])
                            print(canonical(dict(public_read=obj)), flush=True)
                            incoming = parse(sys.stdin.buffer.readline(web.MAX_RESPONSE+1), web.MAX_RESPONSE)
                            conn.sendall(canonical(web.result(incoming)).encode())
                            continue
                        index = validate_request(obj, self.pin, seen, capacity=self.capacity, shared=self.shared)
                        require(index == entry.data and cap["calls_used"] > index and not cap["paused"]
                                and not cap["expired"], "control_denied")
                        seen.add(index)
                        callback=self.after_reply
                        if callback is not None:
                            callback()
                        if self.check_prompt is not None:
                            self.check_prompt(obj["prompt"])
                        print(canonical(dict(turn=obj)), flush=True)
                        incoming = parse(sys.stdin.buffer.readline(32769), 32768)
                        if self.allow_outage and any(incoming == {"unavailable": k} for k in UNAVAILABLE):
                            # No content reaches the native adapter. Its nonzero exit
                            # is recorded by shellm. Keep every earlier successful turn.
                            self.interrupted.append(hashed(obj["prompt"]))
                            conn.shutdown(socket.SHUT_RDWR)
                            continue
                        require(not self.interrupted, "interrupted")
                        duration = limits.WINDOW_SECONDS if self.shared and limits.private_shell(
                            obj["prompt"]["system"]) else None
                        reply = decode(incoming, obj["prompt"]["max_output"],operator=True, shared=self.shared,
                                       span=duration)
                        conn.sendall(canonical(reply).encode())
                        self.requests.append(dict(index=index, sha256=hashed(obj["prompt"]),
                                                  messages=len(obj["prompt"]["messages"]),
                                                  usage=reply["usage"]))
        except Exception as exc:
            self.failure = str(exc) if isinstance(exc, (Fault, Rejected)) else type(exc).__name__
            for conn in self.server:
                try:
                    conn.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
