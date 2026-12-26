"""Exercise bounded, signed Care recovery on three new synthetic owner lifecycles."""
import argparse
import json
from pathlib import Path
from shlex import quote
import time

from continuity_fixture import invoke
from test_managed_native import bash
from test_workspace import continuity

from experiments.personal_state import replay as panel
from experiments.personal_state.paired_history.run import Panel
from pisces_h01.codec import canonical
from pisces_h01.continuity.care_candidate import KIND, REVIEW_SOURCE
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.impression_care import FIELDS, ResumeScope
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.personal_state import Channel
from pisces_h01.continuity.threads import Threads
from ..run import FILE, HOUR, effect_readback, historical, substitute

ROOT = Path(__file__).parent.parent
CASES = ("restart_once", "repeat_limit", "refused_renewal")


class Recovery(Panel):
    def measure(self, case):
        source = json.loads((ROOT / "dormant" / "WORLDS.json").read_text())
        start = self.clock() + source["clock_lead_hours"] * HOUR
        channels = {(topic, field): Channel(topic, field, f"resume.{topic}.{field}")
                    for topic in ("target", "unrelated") for field in sorted(FIELDS)}
        history = historical(source["confirmation"][0], "a", "full")
        thread, scope = None, None
        attempts, recovered = [], []
        audit = dict(case=case, external_calls=0)

        def reviews():
            return (scope,) if scope else ()

        async def intake(j, setup, gate, _provider):
            nonlocal thread
            threads = Threads(j)
            threads.transition(setup, threads.get(setup)[0].version, "archived", "Complete fixture setup")
            thread = threads.open()
            for hour, topic, field, value, until in history:
                self.clock.t = start + hour * HOUR
                await self.add(gate, thread, channels[topic, field], value,
                               until=None if until is None else start + until * HOUR)
            self.assertTrue((await gate.submit(invoke(thread, body="Archive intake only."))).usable)
            router = Cognition(Host(gate, self.native))
            await gate.inbox.project(router.route)
            threads.transition(thread, threads.get(thread)[0].version, "dormant", "Historical intake complete")

        async def bind(j, setup, gate, revision, *, allowed=True):
            nonlocal scope
            threads = Threads(j)
            threads.transition(setup, threads.get(setup)[0].version, "archived", "Complete fixture setup")
            self.clock.t = start + revision
            scope = ResumeScope(thread, panel.SUBJECT, panel.SCOPE, tuple(channels.values()))
            segment, resource = scope.coordinate()
            authority = dict(scope.approval(j, revision), allowed=allowed)
            await gate.inbox.receive(Observation(REVIEW_SOURCE, segment, revision, self.clock(),
                canonical(authority), "synthetic", phase="final" if revision == 1 else "edited",
                coverage="covered", threads=(thread,), effects=(resource,)))
            router = Cognition(Host(gate, self.native))
            await gate.inbox.project(router.route)
            self.assertFalse(list(gate.inbox.relevant(thread)))

        async def select_without_launch(j, setup, gate, _provider, *, revision=1):
            await bind(j, setup, gate, revision)
            if revision > 1:
                result = gate.image_cognition.recover_idle()
                recovered.append(result)
                self.assertEqual(result, "care_not_started")
            await gate.compiler.workspace.update()
            self.assertEqual(gate.image_cognition.idle(include_care=True), thread)
            cursor, state, _ = gate.image_cognition._idle_state()
            anchor = state["active"]["id"]
            attempt = j.get("access", anchor, required=True)
            self.assertEqual(attempt.ref, cursor.ref)
            for kind in ("service", "unit", "action"):
                self.assertFalse(any(j.events[r.ref]["epoch"] == j.epoch
                                     and r.data.get("thread") == thread for r in j.items(kind).values()))
            attempts.append(dict(ref=cursor.ref, grant=j.grant, epoch=j.epoch, record=attempt.data))

        async def answer_once(j, setup, gate, _provider):
            await bind(j, setup, gate, 2)
            result = gate.image_cognition.recover_idle()
            recovered.append(result)
            self.assertEqual(result, "care_not_started")
            calls = []
            path = self.native.work / self.control.cfg["probe_dir"] / FILE
            path.parent.mkdir()
            destination = quote(str(path.relative_to(self.native.work)))

            async def respond(packet, _activity, wire):
                cards = [item for item in continuity(wire).get("image_workspace", ()) if item["kind"] == KIND]
                self.assertEqual(len(cards), 1)
                plan = packet.manifest["background_plan"]
                self.assertEqual(plan["sources"][-1], cards[0]["refs"][0])
                self.assertNotEqual(plan["ref"], attempts[0]["ref"])
                calls.append(dict(request=packet.envelope["request"], plan=plan, card=cards[0]["id"]))
                value = substitute(cards)
                payload = quote(canonical({"effect": canonical(value)}))
                return bash(f"printf %s {payload} > {destination}\nFINAL='Review complete.'")

            for backend in gate.providers.values():
                backend.respond = respond
            async with Host(gate, self.native) as host:
                owner = Cognition(host)
                result = await owner.run()
            self.assertEqual(result["phase"], "rounds")
            self.assertEqual(len(calls), 1)
            actions, effects = effect_readback(self, path, calls, j)
            self.assertEqual(len(actions), 1)
            effect, = effects
            self.assertEqual(effect["value"], ["draft", "Autumn tide cards", "South jetty insert"])
            self.assertTrue(effect["bound"])
            self.assertEqual(j.get("thread", thread).data["state"], "dormant")
            self.assertEqual(replay(self.control).checksum(), j.checksum())
            audit.update(calls=calls, actions=actions, effects=effects)

        async def assert_stays_dormant(j, setup, gate, _provider):
            revision = 2 if case == "refused_renewal" else 3
            await bind(j, setup, gate, revision, allowed=case != "refused_renewal")
            result = gate.image_cognition.recover_idle()
            recovered.append(result)
            if case != "restart_once":
                self.assertEqual(result, "care_not_started" if case == "refused_renewal" else "discarded")
            await gate.compiler.workspace.update()
            self.assertIsNone(gate.image_cognition.idle(include_care=True))
            self.assertEqual(j.get("thread", thread).data["state"], "dormant")
            self.assertEqual(replay(self.control).checksum(), j.checksum())
            audit["last_probe_woke"] = False

        def options():
            return self.options(reviews, strict=True, dynamics=True)

        self.drive(intake, **options())
        self.drive(select_without_launch, **options())
        if case == "restart_once":
            self.drive(answer_once, **options())
        elif case == "repeat_limit":
            async def interrupted_again(j, setup, gate, provider):
                await select_without_launch(j, setup, gate, provider, revision=2)
            self.drive(interrupted_again, **options())
        self.drive(assert_stays_dormant, **options())
        audit.update(attempts=attempts, recoveries=recovered, verdict="PASS")
        return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    test = Recovery()
    try:
        test.setUp()
        result = test.measure(args.case)
    finally:
        test.doCleanups()
    result["wall_seconds"] = time.monotonic() - start
    args.output.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
