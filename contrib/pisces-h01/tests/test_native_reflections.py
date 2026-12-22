"""Use actual isolated shell reads and receipts with synthetic providers only."""

import asyncio
from types import SimpleNamespace

import test_paired_public as approval
import test_public_tools as fixture
from continuity_fixture import AsyncCase
from test_managed_native import bash

from pisces_h01 import library, public_read
from pisces_h01.continuity import native_reading
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.public import ReadLease
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from pisces_h01.runtime import session
from sandbox.period_controller import renew_shelf


class NativeReflection(AsyncCase):
    setUp = fixture.PublicTool.setUp

    def test_paired_authority_constructs_both_features_without_dispatch(self):
        from pisces_h01.continuity.gateway import Gateway
        from pisces_h01.continuity.journal import Journal
        from pisces_h01.continuity.policy import Controls
        from sandbox.period_channel import Port, Remote
        from sandbox.period_flash import Link
        from sandbox.period_mail import Client

        case = approval.PublicBoundary()
        case.setUp()
        self.addCleanup(case.doCleanups)
        grant = case.grant()
        journal = Journal(self.control)
        codex = Remote(Port(None, None), grant.backends["codex"])
        deepseek = Link(codex, grant.backends["deepseek"])
        providers = {"codex": codex, "deepseek": deepseek}
        with journal.owner(
            "sample",
            grant.id,
            domain=grant.purpose,
            policy={"fingerprint": grant.fingerprint},
        ):
            gate = Gateway(
                journal,
                Controls(grant),
                providers,
                mirror=codex.reserve,
                workspace=True,
            )
            self.assertTrue(gate.native_reflections and gate.reflections)
            codex.gate = gate

            async def connect():
                return Client(codex)

            client = asyncio.run(connect())
            access = ReadLease(
                gate, client, paired=SimpleNamespace(web_allowed=lambda: True)
            )
            self.assertEqual(access.available(), public_read.UNLIMITED)
            self.assertFalse(journal.items("unit"))
            self.assertIsNone(gate.runner)

    def run_read(self, second, expected):
        case = approval.PublicBoundary()
        case.setUp()
        self.addCleanup(case.doCleanups)
        permission = case.grant()
        draft = library.prepare(
            b"An offline shelf with a small number of pages. " * 120
        )[0]
        card = {
            "title": "Book",
            "summary": "A fictional book.",
            "starts": [{"topic": "Dawn", "page": 1}],
        }
        with session(self.control) as r:
            r.drain()
            library.offer(
                r,
                draft,
                [],
                1,
                book={"sha256": library.index(draft)["sha256"], "card": card},
            )
        calls = []

        class Local:
            limit = public_read.UNLIMITED

            def perform(self, obj):
                req = fixture.outbound(obj["request"])
                calls.append(req)
                if second == "timeout" and len(calls) == 2:
                    return public_read.failure("timeout")
                return {
                    "status": "ok",
                    "untrusted": True,
                    "url": req["url"],
                    "title": "Data",
                    "text": "Report B"
                    if second == "changed" and len(calls) == 2
                    else "Report A",
                    "page": 1,
                    "links": [],
                    "more": False,
                    "truncated": False,
                }

        async def scenario(j, t, g, p):
            async with Host(g, self.native) as host:
                dm = Paired(host, self.store, self.start)
                await asyncio.to_thread(renew_shelf, self.control, permission.web_reads)
                gate = SimpleNamespace(grant=permission, j=j, valid=g.valid)
                lease = ReadLease(gate, Local(), paired=dm)
                host.broker.public = g.compiler.horizon.public = lease
                await dm.poll()
                cog = Cognition(host, direct=dm)
                seen = []

                async def send(packet, active, q):
                    seen.append(bool(packet.manifest.get("background_plan")))
                    code = fixture.command(
                        "open",
                        url="https://example.org/"
                        + (
                            "other"
                            if second == "different" and len(seen) == 2
                            else "report"
                        ),
                    )
                    if second == "shelf":
                        code = "pisces-h01 shelf read 1"
                    return bash(code + "\nFINAL=done")

                p.respond = send

                async def turn():
                    cog.until_rest = cog.next_open = cog.controls.monotonic()
                    await cog.opportunity()
                    self.assertIsNotNone(cog.foreground)
                    stretch = await cog.foreground
                    self.assertEqual(stretch.finish, "local_final", stretch.errors)
                    await cog.finish()
                    return j.get("service", stretch.id)

                before_work = Threads(j).get(t)[1].ref
                first = await turn()
                self.assertEqual(native_reading.previous(j, t), first)
                ts = Threads(j)
                a, b = (
                    ts.open("Tide A", delta={"note": "First measurement."}),
                    ts.open("Tide B", delta={"note": "Second measurement."}),
                )
                refs = [ts.get(i)[1].ref for i in (a, b)]
                ts.revise(
                    t,
                    ts.get(t)[0].version,
                    {
                        "impression": {
                            "cue": "tide",
                            "statement": "The comparison is pending.",
                            "assessment": "tentative",
                            "supports": refs,
                            "challenges": [],
                        }
                    },
                    impression_refs=refs,
                )
                for tid in (a, b, t):
                    ts.transition(tid, ts.get(tid)[0].version, "dormant", "quiet")
                await g.compiler.workspace.update()
                self.assertEqual(g.image_cognition.idle_candidates()[0][-1].thread, t)
                last = await turn()
                self.assertEqual(seen, [False, True])
                self.assertEqual(len(calls), 0 if second == "shelf" else 2)
                label, pair = native_reading.compare(j, first, last, {"synthetic"})
                self.assertEqual(label, expected)
                self.assertEqual(
                    native_reading.compare(j, last, first, {"synthetic"}),
                    native_reading.UNKNOWN,
                )
                self.assertEqual(
                    native_reading.compare(j, first, last, {"outside"}),
                    native_reading.UNKNOWN,
                )
                state = g.image_cognition._idle_state()[2]
                h = state.history[-1]
                self.assertEqual(h.attempts, int(expected != "unknown"))
                self.assertEqual(h.useful, int(expected == "useful"))
                self.assertEqual(j.get("queue", t).data["observation"], expected)
                self.assertEqual(cog.comparisons, int(expected != "unknown"))
                # The research adapter must independently verify two immutable
                # receipts. A changed work revision cannot inherit the result.
                from pisces_h01.continuity.dynamics import Node,State
                from pisces_h01.continuity.dynamics_owner import DynamicsOwner
                adapter=DynamicsOwner(g)
                observations,roots,_=adapter.native_feedback(State((Node(t,(before_work,)),)),{"synthetic"})
                if expected=="unknown":
                    self.assertFalse(observations or roots)
                else:
                    self.assertEqual([x.kind for x in observations],["gain" if expected=="useful" else "repeat"])
                    self.assertEqual(list(roots.values()),[pair])
                self.assertFalse(adapter.native_feedback(State((Node(t,(ts.get(t)[1].ref,)),)),{"synthetic"})[0])
                self.assertEqual(
                    cog.board.weight(t), 1 if expected == "unchanged" else 2
                )
                if expected != "unknown":
                    self.assertEqual(pair, (first.ref, last.ref))
                    self.assertEqual(tuple(h.feedback[0]), (*pair, expected))
                ts = Threads(j)
                self.assertFalse(g.image_cognition._idle_state()[1].get("active"))
                self.assertEqual(ts.get(t)[0].data["state"], "runnable")

        self.drive(
            scenario,
            web_reads=4,
            paired_dm=True,
            calls=7,
            rounds=3,
            duration=300000,
            scheduling=Scheduling(image_cognition=True),
            options={"workspace": True, "local_read_trials": True},
        )
        self.assertGreater(replay(self.control).cursor, 0)

    def test_identical_public_response(self):
        self.run_read("same", "unchanged")

    def test_changed_response_on_same_public_source(self):
        self.run_read("changed", "useful")

    def test_unrelated_addresses_are_unknown(self):
        self.run_read("different", "unknown")

    def test_timeout_is_unknown(self):
        self.run_read("timeout", "unknown")

    def test_unchanged_draft_page(self):
        self.run_read("shelf", "unchanged")
