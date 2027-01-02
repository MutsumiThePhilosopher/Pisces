"""JSON Lines local entry point with separate foreground state and advice work."""

from concurrent.futures import ThreadPoolExecutor
import json
from queue import Empty, Queue
import sys
from threading import Event, Thread
from time import sleep, time

from .control import Denied
from . import semantic


def _read_lines(commands, stream):
    limit = 24_576
    while line := stream.readline(limit + 1):
        if len(line) > limit:
            while line and not line.endswith("\n"):
                line = stream.readline(limit + 1)
            commands.put({"invalid": "事件行超过长度限制"})
            continue
        try:
            command = json.loads(line)
            if not isinstance(command, dict):
                raise ValueError
        except ValueError:
            command = {"invalid": "需要一行 JSON 对象"}
        commands.put(command)


def _read(commands, stream):
    try:
        _read_lines(commands, stream)
    except (UnicodeError, OSError):
        commands.put({"invalid": "无法读取 UTF-8 事件流"})
    finally:
        commands.put(None)


def output(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


class Host:
    def __init__(self, runtime, submit, chatgpt_calls, model, emit=output):
        self.runtime = runtime
        self.submit = submit
        self.chatgpt_calls = chatgpt_calls
        self.model = model
        self.emit = emit
        self.work = None

    def handle(self, command):
        op = command.get("op")
        if "invalid" in command:
            raise ValueError(command["invalid"])
        if op == "event":
            pos = self.runtime.accept(command["event"])
            self.runtime.drain()
            self.poll()
            return {"position": pos, "cursor": self.runtime.cursor}
        if op == "status":
            return self.runtime.status()
        if op == "candidates":
            return {"candidates": self.runtime.candidates()}
        if op == "prepare":
            return self.runtime.prepare(command["subject_ref"], command["expected_rev"], command.get("ttl", 60))
        if op == "execute":
            return {"status": self.runtime.execute(command["action_id"])}
        if op == "run_due":
            return {"actions": self.runtime.run_due()}
        if op == "simulation_status":
            return {"actions": self.runtime.gateway.recent()}
        if op == "simulate_external":
            return self.runtime.send_simulation(command["subject_ref"], command["expected_rev"], command["adapter"])
        if op == "reconcile_simulation":
            return self.runtime.reconcile_simulation(command["action_id"])
        if op == "retry_simulation":
            return self.runtime.retry_simulation(command["action_id"])
        if op == "consult":
            return self.start(command)
        raise ValueError("未知宿主操作")

    def start(self, command):
        self.poll()
        if not self.chatgpt_calls:
            raise Denied("在线语义尚未启用")
        if self.work:
            raise Denied("同一时间只处理一个在线咨询")
        ticket, value = self.runtime.ticket(command["subject_ref"], command.get("ttl", 45), command.get("scope"),
                                            self.chatgpt_calls)
        cancelled = Event()
        if not self.runtime.ticket_current(ticket):
            self.runtime.finish_ticket(ticket["id"], "stale")
            raise Denied("咨询许可或证据已失效")
        future = self.submit(semantic.consult, value, cancelled, max(0, ticket["expires_at"] - time()), self.model)
        self.work = (ticket, future, cancelled)
        return {"ticket": ticket["id"], "revision": ticket["revision"], "status": "running"}

    def poll(self):
        if not self.work:
            return
        ticket, future, cancelled = self.work
        current = self.runtime.ticket_current(ticket)
        if future.done():
            try:
                hypothesis = future.result()
            except semantic.SemanticError as error:
                result = self._finish(ticket["id"], current, str(error))
            else:
                result = self.runtime.receive_advice(ticket["id"], hypothesis)
                if result and not result.pop("notify"):
                    result = None
            self.work = None
        elif not current:
            cancelled.set()
            result = self._finish(ticket["id"], current)
        else:
            return
        if result:
            self.emit({"type": "semantic", "ticket": ticket["id"],
                       "grade": "D3" if result["status"] == "received" else self.runtime.status()["grade"], **result})

    def _finish(self, ticket_id, current, reason=None):
        details = {"reason": reason} if current else {}
        status = self.runtime.finish_ticket(ticket_id, "unavailable" if current else "stale", details)
        return {"status": status, **details} if status else None


def serve(runtime, chatgpt_calls, model, stream=None):
    commands = Queue(maxsize=256)
    reader = Thread(target=_read, args=(commands, stream if stream is not None else sys.stdin), daemon=True)
    reader.start()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pisces-semantic") as pool:
        host = Host(runtime, pool.submit, chatgpt_calls, model)
        eof = False
        try:
            while True:
                host.poll()
                if eof:
                    if host.work is None:
                        break
                    sleep(0.05)
                    continue
                try:
                    command = commands.get(timeout=0.05 if host.work else 1)
                except Empty:
                    if host.work is None and runtime.control.status()["mode"] == "terminated":
                        break
                    continue
                if command is None:
                    eof = True
                    continue
                try:
                    result = host.handle(command)
                    output({"type": "reply", "op": command.get("op"), "ok": True, **result})
                except (KeyError, ValueError, Denied) as error:
                    output({"type": "reply", "op": command.get("op"), "ok": False, "error": str(error)})
        finally:
            if host.work:
                host.work[2].set()
