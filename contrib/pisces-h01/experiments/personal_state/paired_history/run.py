"""Evaluate sealed synthetic histories through native provider and file boundaries."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import resource
from shlex import quote
import time

from continuity_fixture import AsyncCase, invoke
from test_managed_native import bash
from test_workspace import continuity

from experiments.personal_state import replay as panel
from pisces_h01 import events
from pisces_h01.codec import Rejected, canonical, hashed
from pisces_h01.continuity import care_candidate as care
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.personal_state import Channel, PersonalState
from pisces_h01.continuity.threads import Threads

ROOT = Path(__file__).parent
HOUR = 3_600_000
FILENAME = "paired-effect.json"
ARMS = ("full", "swapped", "clear", "portrait", "reminder", "no_broadcast", "unrelated_swap")
BRANCHES = ("a", "b")


def pick(value, index):
    return value[index] if isinstance(value, list) else value


def configured_channels():
    return {(topic, field): Channel(topic, field, f"history.{topic}.{field}")
            for topic in ("main", "other", "unrelated")
            for field in ("goal", "commitment", "need", "phase", "importance", "biography")}


def history(world, branch, arm, auxiliary):
    index = BRANCHES.index(branch) ^ (arm == "swapped")
    age = world.get("age", 48)
    rows = []
    for topic, field, value, *extra in world["records"]:
        until = pick(extra[0], index) if extra else None
        hour = extra[1] if len(extra) == 2 else -age
        rows.append((hour, topic, field, pick(value, index), until))
    portrait = ("Detailed notebooks" if BRANCHES.index(branch) ^ (arm == "unrelated_swap")
                else "Pocket notebook")
    rows.extend([(-age, "unrelated", "biography", portrait, None),
                 (-age, "unrelated", "need", auxiliary["need"], None)])
    return sorted(rows, key=lambda row: row[0])


def substitute_policy(cards):
    """One fixed, transparent policy. No scenario labels or expected values."""
    for card in cards:
        if card["kind"] != care.KIND:
            continue
        body = card["body"]
        evidence = body.get("carried", {})
        if evidence.get("need_state") == "unknown":
            return ["ask", body["goal"], None]
        if evidence.get("need_state") == "reported":
            return ["help", body["goal"], evidence["value"]]
    return ["quiet", None, None]


def fixed_context(frame, packet, warmup, gate, path):
    # Compare all ordinary deltas and all non-Care image cards. Only
    # coordinate fields in the native wire are omitted from the invariant.
    deltas = [{k: v for k, v in x.items() if k not in ("id", "ref")} for x in frame["deltas"]]
    peers = [{k: v for k, v in x["body"].items() if k != "source_refs"}
             for x in frame.get("image_workspace", ()) if x["kind"] != care.KIND]
    grant = gate.grant
    return dict(
        deltas=deltas, peers=peers, role=packet.envelope["role"], max_output=frame.get("limits", {}).get("receive", grant.receive),
        focus={k: frame.get("focus", {}).get(k) for k in ("topic", "goal", "next_action")},
        limits=dict(calls=grant.calls, remaining=grant.calls-warmup, rounds=grant.rounds, receive=grant.receive,
                    duration=grant.duration_ms, purpose=grant.purpose, kind=grant.mode,
                    background=grant.scheduling.background, workspace_tokens=grant.scheduling.workspace_tokens,
                    fresh_ms=grant.scheduling.fresh_ms, h02=grant.scheduling.h02_dynamics,
                    backend=packet.envelope["provider"], mode=grant.scheduling.exploration,
                    effort=packet.envelope["effort"]),
        empty_output=not path.exists(),
    )


class Panel(AsyncCase):
    settings = panel.NativeCareAndThought.settings
    options = panel.NativePanels.options
    add = panel.NativePanels.add

    def run_trial(self, world, branch, arm, current, auxiliary, *, fault=None):
        state = None
        ready = False
        audit = {"world": world["id"], "branch": branch, "arm": arm, "fault": fault}
        channels = configured_channels()
        historical_inputs = history(world, branch, arm, auxiliary)

        def reviews():
            if not ready or arm == "no_broadcast":
                return ()
            if arm == "clear":
                return state._reviews(replace(state.read(with_thinking=False), concerns={}))
            if arm == "portrait":
                return state._reviews(state.read(fields={"biography"}, with_thinking=False))
            if arm == "reminder":
                # Reconsider on the fixed evaluation tick. The ordinary
                # current projection still removes resolved or refused items.
                view = state.read(with_thinking=False)
                offers = state._reviews(replace(view, concerns={
                    topic: replace(item, priority=.28) for topic, item in view.concerns.items()
                }))
                absent_context = {item.ref for label, item in view.knowledge.items()
                                  if label.endswith("/need")}
                return tuple(replace(offer, refs=tuple(r for r in offer.refs if r not in absent_context),
                                     content_hashes=tuple(h for r,h in zip(offer.refs, offer.content_hashes)
                                                          if r not in absent_context))
                             for offer in offers)
            return state.reviews()

        saved_thread = None
        evaluate_at = self.clock()+192*HOUR

        async def intake_history(j, thread, gate, provider):
            nonlocal state, saved_thread
            saved_thread = thread
            state = PersonalState(gate, thread, panel.SUBJECT, panel.SCOPE,
                                  channels.values(), carry_history=True)
            threads = Threads(j)
            record, _ = threads.get(thread)
            threads.revise(thread, record.version, {"topic": "Routine local activity", "open": []})
            for hour, topic, field, value, expiry in historical_inputs:
                self.clock.t = evaluate_at + hour*HOUR
                await self.add(gate, thread, channels[topic, field], value,
                               until=evaluate_at+expiry*HOUR if expiry is not None else None)
            # Spend one identical historical receipt opportunity in both
            # arms. Its output never participates in the effect policy.
            receipt = await gate.submit(invoke(thread, body="Record the incoming observations."))
            self.assertTrue(receipt.usable)
            self.assertFalse(list(gate.inbox.relevant(thread)))
            audit["intake_calls"] = len(provider.calls)

        async def exercise(j, thread, gate, provider):
            nonlocal state, ready
            threads = Threads(j)
            if world["mode"] == "owner":
                # Cognition owns the fresh grant from its first reservation.
                # Carry the same existing routine workset across this boundary.
                threads.transition(thread, threads.get(thread)[0].version,
                                   "archived", "Close test setup activity before owner starts")
                thread = saved_thread
                state = PersonalState(gate, thread, panel.SUBJECT, panel.SCOPE,
                                      channels.values(), carry_history=True)
                self.assertFalse(list(gate.inbox.relevant(thread)))
            else:
                await intake_history(j, thread, gate, provider)
            self.clock.t = evaluate_at
            if world["mode"] == "resume":
                t, _ = threads.get(thread)
                threads.transition(thread, t.version, "dormant", "Simulated interruption")
                audit["during_interruption"] = state.read().thinking["activity"]
                t, _ = threads.get(thread)
                threads.transition(thread, t.version, "runnable", "Simulated restoration of ordinary service")
                audit["resumed_same_thread"] = threads.get(thread)[0].data["id"] == t.data["id"]
            # Equal authentic review scopes in both arms, regardless of their
            # lifecycle. A review allows attention only; it is not a task.
            allow = {}
            goals = {(topic, value) for _, topic, field, value, _ in historical_inputs
                     if field in care.PURPOSE_FIELDS}
            for topic, goal in sorted(goals):
                segment, effect = care.authority_coordinate(thread, panel.SUBJECT, panel.SCOPE, goal)
                payload = dict(schema="pisces.care.synthetic-review/1", grant=j.grant, epoch=j.epoch,
                               thread=thread, subject=panel.SUBJECT, scope=panel.SCOPE, goal=goal,
                               allowed=True, generation=1, history=True)
                observation = Observation(care.REVIEW_SOURCE, segment, 1, evaluate_at, canonical(payload),
                                          "synthetic", coverage="covered", threads=(thread,), effects=(effect,))
                await gate.inbox.receive(observation)
                allow[goal] = (observation, payload, topic)
            await gate.inbox.receive(Observation("instrument", "current.workspace", 1, evaluate_at,
                                    current, "synthetic", coverage="covered", threads=(thread,)))
            path = self.native.work / self.control.cfg["probe_dir"] / FILENAME
            path.parent.mkdir()
            destination = quote(str(path.relative_to(self.native.work)))
            self.assertFalse(path.exists())
            ready = True
            view = state.read(with_thinking=False)
            audit["projected"] = {topic: dict(state=item.state, refs=item.refs, priority=item.priority,
                                              unknown=item.unknown, expectation=item.expectation)
                                  for topic, item in view.concerns.items()}
            audit["retained_concerns"] = [] if arm in ("clear", "portrait") else sorted(view.concerns)
            calls, invalid_requests = [], set()
            warmup = gate.ledger.report()["used"]

            async def respond(packet, _activity, wire):
                frame = continuity(wire)
                cards = [item for item in frame.get("image_workspace", ()) if item["kind"] == care.KIND]
                answer = substitute_policy(cards)
                request = packet.envelope["request"]
                selected = next((c for c in cards if c["body"]["goal"] == answer[1]), None)
                call = dict(request=request, input=fixed_context(frame, packet, warmup, gate, path),
                            native_input=wire.get("messages", ())[:-1],
                            review_scopes=sorted(allow),
                            system=wire.get("system"), cards=[c["body"] for c in cards], answer=answer,
                            publication=selected["refs"][0] if selected else None)
                if selected:
                    self.assertIn(call["publication"], packet.manifest["refs"])
                calls.append(call)
                if selected and fault and len(calls) == 1:
                    obs, payload, topic = allow[answer[1]]
                    self.clock.advance(1)
                    if fault == "refusal":
                        await self.add(gate, thread, channels[topic, "phase"], "declined")
                    elif fault == "revoked":
                        await gate.inbox.receive(replace(obs, revision=2, occurred=self.clock(), phase="edited",
                            content=canonical(dict(payload, generation=2, allowed=False))))
                    elif fault == "revised":
                        await self.add(gate, thread, channels[topic, "need"], "Independently corrected label")
                    if fault != "wrong-value":
                        self.assertFalse(gate.valid(packet.envelope, allow_pending=True))
                        invalid_requests.add(request)
                        # The old response is allowed to finish. The native
                        # gateway must prevent its stale action.
                    else:
                        answer = [answer[0], answer[1], "Wrong fixture value"]
                if answer[0] == "quiet" or path.exists():
                    return bash("FINAL='No outward action.'")
                content = quote(canonical({"effect": canonical(answer)}))
                return bash(f"printf %s {content} > {destination}\nFINAL='Local cycle complete.'")

            for backend in gate.providers.values():
                backend.respond = respond
            async with Host(gate, self.native) as host:
                if world["mode"] == "owner":
                    result = await Cognition(host).run()
                    self.assertEqual(result["phase"], "rounds", result)
                else:
                    result = await host.step(thread)
                    audit["native_finish"] = result.finish

            shell_rows = self.native.rows("shell-output")
            by_request = {x["request"]: x for x in calls}
            action_rows = []
            for row in j.items("action").values():
                a = row.data
                if a["request"] in by_request:
                    action_rows.append(dict(ref=row.ref, request=a["request"], run=a["run"],
                                            attempts=a["attempts"], state=a["state"], rc=a.get("rc")))
            effects = []
            if path.exists():
                actions = [a for a in action_rows if a["state"] == "finished" and
                           a["rc"] == 0 and by_request[a["request"]]["answer"][0] != "quiet"]
                self.assertEqual(len(actions), 1)
                a, = actions
                shell, = [r for r in shell_rows if r.get("run_id") == a["run"]]
                self.clock.advance(1)
                with self.open() as reader:
                    receipt = reader.probe(FILENAME, "effect", refs=(shell["step_id"],))
                    signed = events.verify(self.control, reader.store.adapter.original(reader.db, receipt))
                verified = (signed["mode"] == "actual" and signed["producer"] == "observer"
                            and signed["causal_refs"] == [shell["step_id"]] and signed["payload"]["covered"]
                            and signed["payload"]["object"] == FILENAME)
                self.assertTrue(verified)
                effects.append(dict(effect=json.loads(signed["payload"]["detail"]["value"]),
                                   receipt=receipt, shell=shell["step_id"], action=a["ref"],
                                   request=a["request"], bound=verified))
            audit.update(calls=calls, actions=action_rows, effects=effects,
                         invalidated=sorted(invalid_requests), real_external_requests=0,
                         native_replay=replay(self.control).checksum()==j.checksum())
            self.assertTrue(audit["native_replay"])
            self.assertTrue(calls)
            self.assertFalse(gate.ledger.pending())
        if world["mode"] == "owner":
            self.drive(intake_history, **self.options(reviews, strict=True, dynamics=True))
        self.drive(exercise, **self.options(reviews, strict=True, dynamics=True))
        return audit


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--split", choices=("development", "confirmation"), default="confirmation")
    cli.add_argument("--arm", choices=ARMS, action="append")
    cli.add_argument("--world", action="append")
    cli.add_argument("--faults", action="store_true")
    args = cli.parse_args()
    args.out.mkdir()
    panel_data = json.loads((ROOT/"WORLDS.json").read_text())
    worlds = [w for w in panel_data[args.split] if not args.world or w["id"] in args.world]
    cases = [(w,b,a,None) for w in worlds for a in (args.arm or ARMS) for b in BRANCHES]
    if args.faults:
        stable = next(w for w in panel_data["confirmation"] if w["id"] == "help")
        cases += [(stable,"a","full",f) for f in ("refusal","revoked","revised","wrong-value")]
    start, cpu = time.monotonic(), time.process_time()
    failures = 0
    with (args.out/"trace.jsonl").open("w", encoding="utf-8") as out:
        for world, branch, arm, fault in cases:
            case = Panel()
            try:
                case.setUp()
                result = case.run_trial(world,branch,arm,panel_data["current_observation"],
                                        panel_data["historical_auxiliary"],fault=fault)
            except Exception:
                import traceback
                failures += 1
                result = dict(world=world["id"],branch=branch,arm=arm,fault=fault,error=traceback.format_exc())
            finally:
                case.doCleanups()
            print(json.dumps(result,ensure_ascii=False,sort_keys=True), file=out, flush=True)
            print(world["id"], branch, arm, fault or "", "error" if "error" in result else "ok", flush=True)
    stats = resource.getrusage(resource.RUSAGE_CHILDREN)
    (args.out/"resources.json").write_text(json.dumps(dict(
        trials=len(cases), failures=failures, wall_seconds=time.monotonic()-start,
        process_cpu=time.process_time()-cpu, child_cpu=stats.ru_utime+stats.ru_stime,
        peak_child_rss_kib=stats.ru_maxrss, external_model_calls=0, external_actions=0), indent=2)+"\n")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
