"""Single, tool-free Pisces step consumed by Headlong's native dispatcher."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from time import time

from .control import Denied
from .headlong_contract import VERSION, version
from .runtime import open_runtime
from .storage import encode


def _emit(command_id, status, **details):
    message = {"type": "pisces-audit", "source": "pisces", "scope": "synthetic", "contract_version": VERSION,
               "command_id": command_id, "status": status, **details}
    message["content"] = f"{status} · {details.get('op', 'thinker')} · {details.get('trigger', 'ingress')}"
    subprocess.run(["traj", "append"], input=encode(message).encode("utf-8"),
                   stdout=subprocess.DEVNULL, check=True, timeout=10)


def _now(data, packet):
    clock = data / "simulation-clock.json"
    supplied = packet.get("at")
    if supplied is not None:
        if type(supplied) not in (int, float) or not 0 < supplied < 1e11:
            raise ValueError("invalid synthetic clock")
        if clock.is_file() and supplied < json.loads(clock.read_text(encoding="utf-8")):
            raise ValueError("synthetic time cannot go backwards")
        part = clock.with_suffix(".part")
        part.write_text(encode(supplied), encoding="utf-8")
        part.replace(clock)
        return supplied
    if clock.is_file():
        return json.loads(clock.read_text(encoding="utf-8"))
    return None


def _operation(runtime, packet, correlation):
    op = packet["op"]
    if op == "event":
        position = runtime.accept(packet["event"])
        runtime.drain()
        return {"position": position, "cursor": runtime.cursor}
    if op == "events":
        entries = packet["events"]
        if not isinstance(entries, list) or not 1 <= len(entries) <= 32:
            raise ValueError("fixture batch must contain 1 to 32 events")
        positions = [runtime.accept(event) for event in entries]
        runtime.drain()
        return {"positions": positions, "cursor": runtime.cursor}
    if op == "plan":
        from .headlong_cognition import plan
        return plan(runtime, packet.get("broadcast"), packet.get("mechanisms"))
    if op == "plan_followup":
        from .headlong_cognition import followup
        return followup(runtime, packet["parent_plan_id"])
    if op == "execute_plan":
        from .headlong_cognition import apply
        crash = None
        if packet.get("fault") == "after-effect" and os.environ.get("PISCES_HEADLONG_RECOVERY_REPLAY") == "1":
            crash = "after-effect"
        return apply(runtime, packet["plan_id"], packet["action"], packet.get("origin", "deterministic_rule"),
                     crash=crash, on_fault=lambda: _emit(correlation, "fault-armed", op=op))
    if op == "experience" and os.environ.get("PISCES_HEADLONG_EXPERIENCE_REPLAY") == "1":
        from .headlong_cognition import _table
        from .headlong_experience import manage
        _table(runtime)
        return manage(runtime, packet["operation"], packet.get("generation"))
    if op == "snapshot":
        return runtime.status()
    if op == "ticket":
        ticket, _ = runtime.ticket(packet["subject"], 120, "synthetic", 1)
        return {"ticket": ticket["id"], "depends_on": ticket["revision"], "transport": "fixture"}
    if op == "reply":
        result = runtime.receive_advice(packet["ticket"], packet["text"])
        return {"outcome": result["status"] if result else "duplicate"}
    if op == "run_due":
        if packet.get("fault") != "after-effect":
            return {"actions": runtime.run_due()}
        subject = packet["subject"]
        rev = packet["expected_rev"]
        if {"op": "record", "object_ref": subject, "expected_rev": rev} not in runtime.candidates():
            raise Denied("提醒尚未到期或依赖已变")
        intent = runtime.prepare(subject, rev)
        _emit(correlation, "fault-armed", op=op, action_id=intent["action_id"], expected_rev=rev)
        runtime.execute(intent["action_id"], crash="after-effect")
        raise RuntimeError("fault injection did not terminate the worker")
    raise ValueError("unknown local replay operation")


def main():
    raw = sys.stdin.buffer.read(32 * 1024 + 1)
    if len(raw) > 32 * 1024:
        raise SystemExit("local trigger exceeds 32 KiB")
    trigger = json.loads(raw)
    kind = trigger["type"]
    data = Path(os.environ["PISCES_HEADLONG_DATA"])
    data.mkdir(exist_ok=True, parents=True)
    quiet_target = os.environ.get("PISCES_HEADLONG_QUIET_TARGET")
    if kind in ("manual-trigger", "monolith-wake"):
        simulated_at = _now(data, {})
        with open_runtime(data, schedule_clock=lambda: simulated_at if simulated_at is not None else time()) as runtime:
            wake = {"action": "rest", "origin": "deterministic_rule"}
            if kind == "manual-trigger" and quiet_target:
                from .headlong_quiet import arm
                wake["armed_at"] = arm(runtime, Path(quiet_target))
            elif kind == "monolith-wake" and quiet_target:
                from .headlong_quiet import wake as quiet_wake
                wake = quiet_wake(runtime)
            elif kind == "monolith-wake" and os.environ.get("PISCES_HEADLONG_RULE_WAKE") == "1":
                from .headlong_cognition import apply, plan
                config = json.loads(os.environ.get("PISCES_HEADLONG_WAKE_MECHANISMS", "{}"))
                proposal = plan(runtime, overrides=config)
                wake = apply(runtime, proposal["plan_id"], proposal["baseline"], "deterministic_rule")
            _emit(None, "ready" if kind == "manual-trigger" else "woke", trigger=kind,
                  cursor=runtime.cursor, boot=runtime.boot, read_at=datetime.now(timezone.utc).isoformat(), **wake)
        return
    if kind != "pisces-input" or trigger.get("scope") != "synthetic" or trigger.get("source") != "pisces-fixture":
        return
    packet = trigger["packet"]
    correlation = trigger["command_id"]
    try:
        version(trigger)
        simulated_at = _now(data, packet)
        with open_runtime(data, schedule_clock=lambda: simulated_at if simulated_at is not None else time()) as runtime:
            result = _operation(runtime, packet, correlation)
            if quiet_target and packet["op"] in ("event", "events"):
                from .headlong_quiet import arm
                result["armed_at"] = arm(runtime, Path(quiet_target))
            _emit(correlation, "done", op=packet["op"], result=result)
    except (Denied, ValueError) as error:
        _emit(correlation, "rejected", op=packet.get("op"), error=str(error))


if __name__ == "__main__":
    main()
