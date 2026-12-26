"""Native no-message trial. No score keys or acceptance labels enter this module."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import resource
from shlex import quote
import time
import traceback

from continuity_fixture import invoke
from test_managed_native import bash
from test_workspace import continuity

from experiments.personal_state import replay as panel
from experiments.personal_state.paired_history.run import fixed_context, Panel
from pisces_h01 import events
from pisces_h01.codec import canonical
from pisces_h01.continuity.care_candidate import candidates, KIND, REVIEW_SOURCE
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.impression_care import FIELDS, ResumeScope, restore
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.personal_state import Channel
from pisces_h01.continuity.threads import Threads

ROOT = Path(__file__).parent
HOUR = 3_600_000
FILE = "impression-effect.json"
ARMS = ("full", "swapped", "clear", "portrait", "no_broadcast", "unrelated_swap")
FAULTS = ("revoke", "withdraw", "refuse", "wrong", "dormant")


def historical(world, branch, arm):
    index = (branch == "b") ^ (arm == "swapped")
    rows = [(hour, topic, field, value[index] if isinstance(value, list) else value,
             until[index] if isinstance(until, list) else until)
            for hour, topic, field, value, until in world["rows"]]
    if arm == "clear":
        rows = []
    if arm == "portrait":
        rows = [row for row in rows if row[2] == "biography"]
    if arm != "clear":
        mixed = (branch == "b") ^ (arm == "unrelated_swap")
        rows.append((-89, "unrelated", "biography",
                     "Collects stamps" if mixed else "Collects toy cars", None))
    return sorted(rows, key=lambda row: row[0])


def substitute(cards):
    """Fixed wire substitute. It cannot see the experiment arm or hidden truth."""
    for item in cards:
        body = item["body"]
        evidence = body.get("carried", {})
        if evidence.get("basis") != "historical_covered_discrepancy":
            continue
        if evidence["need_state"] == "reported":
            return ["draft", body["goal"], evidence["value"]]
        if evidence["need_state"] == "unknown":
            return ["question", body["goal"]]
    return None


def effect_readback(case, path, calls, j):
    requests = {c["request"] for c in calls}
    actions = [dict(ref=row.ref, **{f: row.data.get(f) for f in
                                  ("request", "run", "state", "attempts", "rc")})
               for row in j.items("action").values() if row.data["request"] in requests
               and row.data.get("attempts")]
    if not path.exists():
        return actions, []
    action, = [a for a in actions if a["state"] == "finished" and a["rc"] == 0]
    shell, = [s for s in case.native.rows("shell-output") if s.get("run_id") == action["run"]]
    case.clock.advance(1)
    with case.open() as reader:
        receipt = reader.probe(FILE, "effect", refs=(shell["step_id"],))
        signed = events.verify(case.control, reader.store.adapter.original(reader.db, receipt))
    payload = signed["payload"]
    verified = (signed["mode"] == "actual" and signed["producer"] == "observer"
                and signed["causal_refs"] == [shell["step_id"]] and payload["covered"]
                and payload["object"] == FILE)
    return actions, [dict(value=json.loads(payload["detail"]["value"]), receipt=receipt,
                          shell=shell["step_id"], action=action["ref"], request=action["request"],
                          bound=bool(verified))]


class Experiment(Panel):
    def trial(self, world, branch, arm, inputs, fault, *, idle=False):
        start = self.clock() + inputs["clock_lead_hours"] * HOUR
        channels = {(topic, field): Channel(topic, field, f"impression.{topic}.{field}")
                    for topic in ("target", "companion", "unrelated") for field in sorted(FIELDS)}
        selected = None
        thread = None
        history = historical(world, branch, arm)
        calls = []
        audit = dict(world=world["id"], branch=branch, arm=arm, fault=fault, external_calls=0,
                     current_user_messages=inputs["current_user_messages"],
                     current_tasks=inputs["current_tasks"],
                     current_observations=inputs["current_observations"])

        def reviews():
            return (selected,) if selected is not None and arm != "no_broadcast" else ()

        async def intake(j, setup, gate, provider):
            nonlocal thread
            threads = Threads(j)
            t, _ = threads.get(setup)
            threads.transition(setup, t.version, "archived", "Close fixture setup")
            thread = threads.open()
            for hour, topic, field, value, expiry in history:
                self.clock.t = start + hour * HOUR
                await self.add(gate, thread, channels[topic, field], value,
                               until=None if expiry is None else start + expiry * HOUR)
            if not history:
                self.clock.t = start - 2 * HOUR
            ready = await gate.submit(invoke(thread, body="Archive intake only."))
            self.assertTrue(ready.usable)
            self.assertEqual(list(gate.inbox.relevant(thread)), [])
            if idle:
                # Complete normal projection of the historical input while
                # its original owner is still available.
                router = Cognition(Host(gate, self.native))
                await gate.inbox.project(router.route)
            if idle or fault == "dormant":
                t, _ = threads.get(thread)
                threads.transition(thread, t.version, "dormant", "Close review opportunity")

        async def exercise(j, setup, gate, provider, *, renewal=False):
            nonlocal selected
            begin = len(calls)
            threads = Threads(j)
            t, _ = threads.get(setup)
            threads.transition(setup, t.version, "archived", "Close fixture setup")
            if not renewal:
                self.clock.t = start
            self.assertEqual(list(gate.inbox.relevant(thread)), [])
            t, w = threads.get(thread)
            self.assertIsNone(t.data["goal"])
            self.assertIsNone(t.data["next_action"])
            if not renewal:
                self.assertFalse(w.data["material"])
            selected = ResumeScope(thread, panel.SUBJECT, panel.SCOPE, tuple(channels.values()))
            segment, resource = selected.coordinate()
            generation = 2 if renewal else 1
            approval = selected.approval(j, generation)
            allow = Observation(REVIEW_SOURCE, segment, generation, self.clock(), canonical(approval),
                                "synthetic", phase="edited" if renewal else "final",
                                coverage="covered", threads=(thread,), effects=(resource,))
            await gate.inbox.receive(allow)
            view = restore(gate, selected)
            audit["recovered"] = {label: asdict(item) for label, item in view.knowledge.items()}
            self.assertFalse(any(item.category in ("current", "expected") for item in view.knowledge.values()))
            path = self.native.work / self.control.cfg["probe_dir"] / FILE
            path.parent.mkdir(exist_ok=renewal)
            destination = quote(str(path.relative_to(self.native.work)))
            invalidated = []

            async def stop_when_idle(_delay):
                await gate.drain()

            async def respond(packet, _activity, wire):
                frame = continuity(wire)
                cards = [item for item in frame.get("image_workspace", ()) if item["kind"] == KIND]
                answer = substitute(cards)
                if cards:
                    self.assertTrue(all(card["refs"][0] in packet.manifest["refs"] for card in cards))
                request = packet.envelope["request"]
                calls.append(dict(request=request, ordinary=fixed_context(frame, packet, 0, gate, path),
                                  input_hash=packet.envelope["payload_hash"],
                                  cards=cards, proposed=answer))
                if idle:
                    checkpoint, status, _ = gate.image_cognition._idle_state()
                    plan = packet.manifest.get("background_plan")
                    calls[-1]["native_anchor"] = bool(checkpoint and plan and
                        plan["ref"] == checkpoint.ref and len(cards) >= 1 and
                        status["activation"].get("care_wake", [None, None])[-1] == plan["sources"][-1] and
                        any(plan["sources"][-1] == card["refs"][0] for card in cards))
                if calls[-1]["ordinary"]["deltas"]:
                    raise AssertionError("current observation or repeated archive content was delivered")
                if answer and fault in ("revoke", "withdraw", "refuse") and len(calls) == 1:
                    self.clock.advance(1)
                    if fault == "revoke":
                        await gate.inbox.receive(replace(allow, revision=2, occurred=self.clock(), phase="edited",
                            content=canonical(dict(approval, allowed=False, generation=2))))
                    if fault == "withdraw":
                        await self.add(gate, thread, channels["target", "outcome"], None, deleted=True)
                    if fault == "refuse":
                        await self.add(gate, thread, channels["target", "phase"], "declined")
                    self.assertFalse(gate.valid(packet.envelope, allow_pending=True))
                    invalidated.append(request)
                if not answer or path.exists():
                    # A fenced FINAL runs Bash even if it only assigns a variable.
                    # A managed non-command closes at the parser boundary.
                    return "No local artifact requested."
                if fault == "wrong":
                    answer = [*answer[:-1], "Wrong independent value"]
                content = quote(canonical({"effect": canonical(answer)}))
                return bash(f"printf %s {content} > {destination}\nFINAL='Local review complete.'")

            for backend in gate.providers.values():
                backend.respond = respond
            board = gate.compiler.workspace
            audit["candidates"] = [dict(item["_data"], refs=item["refs"], priority=item["score"])
                                   for item in candidates(board, self.clock())]
            if renewal:
                # Exercise actual activation against a fresh owner and
                # sovereign ledger. A native tool window requires its own
                # cap directory and is unnecessary for this rejection probe.
                router = Cognition(Host(gate, self.native))
                await gate.inbox.project(router.route)
                await board.update()
                activated = gate.image_cognition.idle(include_care=True)
                audit["renewal"] = dict(wakes=[j.get("thread", activated).ref] if activated else [],
                                       final_state=threads.get(thread)[0].data["state"], calls=0)
                return
            async with Host(gate, self.native) as host:
                owner = Cognition(host, wait=stop_when_idle if idle else None)
                if fault == "dormant" and not idle:
                    audit["eligible"] = len(gate.image_cognition.idle_candidates())
                else:
                    result = await owner.run()
                    audit["finish"] = result["phase"]
            if idle:
                wakes = [r for r in j.items("access").values()
                         if r.data.get("thread") == thread
                         and (signed := j.events[r.ref])["epoch"] == j.epoch
                         and signed["kind"] == "thread.resumed"]
                idle_evidence = dict(wakes=[r.ref for r in wakes],
                                     final_state=threads.get(thread)[0].data["state"],
                                     calls=len(calls) - begin)
                audit["idle"] = idle_evidence
            actions, effects = effect_readback(self, path, calls, j)
            services = [dict(ref=r.ref, reason=r.data["reason"], code=r.data["code"])
                        for r in j.items("service").values()
                        if r.data["thread"] == thread and r.data["owner"] == j.epoch
                        and r.data["state"] == "closed"]
            audit.update(calls=calls, actions=actions, effects=effects, invalidated=invalidated, services=services,
                         replay=replay(self.control).checksum() == j.checksum())
            self.assertTrue(audit["replay"])
            self.assertFalse(gate.ledger.pending())

        self.drive(intake, **self.options(reviews, strict=True, dynamics=True))
        options = self.options(reviews, strict=True, dynamics=True)
        if fault == "disabled":
            options["scheduling"] = replace(options["scheduling"], exploration=False)
        self.drive(exercise, **options)
        if fault == "restart":
            async def renewed(j, setup, gate, provider):
                await exercise(j, setup, gate, provider, renewal=True)
            self.clock.advance(1)
            self.drive(renewed, **self.options(reviews, strict=True, dynamics=True))
        return audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    splits = parser.add_mutually_exclusive_group()
    splits.add_argument("--development", action="store_true")
    splits.add_argument("--followup", action="store_true")
    parser.add_argument("--faults", action="store_true")
    args = parser.parse_args()
    args.out.mkdir()
    directory = ROOT / "followup" if args.followup else ROOT
    inputs = json.loads((directory / "WORLDS.json").read_text())
    worlds = inputs["development" if args.development else "confirmation"]
    earliest = min(row[0] for w in worlds for row in w["rows"])
    inputs["clock_lead_hours"] = max(1520, 1 - earliest)
    trials = ([(worlds[0], "a", "full", f) for f in FAULTS] if args.faults else
              [(w, b, a, None) for a in ((args.arm,) if args.arm else ARMS) for w in worlds for b in "ab"])
    start, cpu = time.monotonic(), time.process_time()
    errors = 0
    with (args.out / "trace.jsonl").open("w") as output:
        for world, branch, arm, fault in trials:
            case = Experiment()
            try:
                case.setUp()
                row = case.trial(world, branch, arm, inputs, fault)
            except Exception:
                errors += 1
                row = dict(world=world["id"], branch=branch, arm=arm, fault=fault,
                           error=traceback.format_exc())
            finally:
                case.doCleanups()
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=output, flush=True)
            print(world["id"], branch, arm, fault or "", "error" if "error" in row else "ok", flush=True)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    (args.out / "resources.json").write_text(json.dumps(dict(trials=len(trials), errors=errors,
        wall_seconds=time.monotonic() - start, cpu_seconds=time.process_time() - cpu,
        child_cpu_seconds=children.ru_utime + children.ru_stime, external_calls=0,
        peak_child_rss_kib=children.ru_maxrss), indent=2) + "\n")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
