"""Real tool, Bash, receipt and replay path. All providers and web traffic are simulated."""

import asyncio
import secrets
import shlex
from types import SimpleNamespace

import test_managed_public as subject
import test_paired_public as approval
from continuity_fixture import AsyncCase
from test_managed_messages import info
from test_managed_native import bash

from pisces_h01 import library, public_read
from pisces_h01.codec import canonical
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.increment import write
from pisces_h01.continuity.public import ReadLease
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.public_choices import GUIDE, guided, outbound
from pisces_h01.runtime import replay as replay_h01
from pisces_h01.runtime import session
from sandbox.continuity_vault import unsettled
from sandbox.period_controller import renew_shelf


def command(op, **terms):
    return "printf '%s' " + shlex.quote(canonical(terms)) + " | pisces-h01 web " + op


class PublicTool(AsyncCase):
    setUp = subject.Reading.setUp
    post = subject.Reading.post

    def test_connected_search_follow_timeout_no_replay_or_command(self):
        case = approval.PublicBoundary()
        case.setUp()
        self.addCleanup(case.doCleanups)
        permission = case.grant()
        term = "小行星 星历 开放数据"
        lookup = command("search", query=term)
        target = "https://example.org/report"
        second = command("open", url=target)
        private = command("search", query="a private title is kept on the shelf")
        wrong = command("open", url="https://localhost/blocked")
        clue = "local" + secrets.token_hex(7)
        another = "next" + secrets.token_hex(7)
        calls = []

        class Local:
            limit = public_read.UNLIMITED

            def perform(self, obj):
                req = outbound(obj["request"])
                calls.append((obj["index"], req))
                if len(calls) == 3:
                    return public_read.failure("timeout")
                result = {
                    "status": "ok",
                    "untrusted": True,
                    "url": target if len(calls) == 2 else "https://example.org/search",
                    "title": "Only data",
                    "text": (clue if len(calls) == 1 else another)
                    + " $(touch injected)",
                    "page": 1,
                    "links": [{"title": "Another", "url": target}],
                    "more": False,
                    "truncated": False,
                }
                return result

        draft = "A private title is kept on the shelf."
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

        async def scenario(j, t, g, p):
            async with Host(g, self.native) as host:
                dm = Paired(host, self.store, self.start)
                await asyncio.to_thread(renew_shelf, self.control, permission.web_reads)
                client = Local()
                # Only the read lease uses paired terms. The dispatcher and providers
                # remain synthetic. No external web or LLM adapters are registered.
                lease = ReadLease(
                    SimpleNamespace(grant=permission, j=j, valid=g.valid),
                    client,
                    paired=dm,
                )
                host.broker.public = g.compiler.horizon.public = lease
                await dm.poll()
                trace = []

                async def send(packet, active, q):
                    data = packet.raw.decode()
                    limits = info(q)["orientation"]["available"]
                    self.assertIn("attention", info(q)["orientation"])
                    trace.append(limits["public_limit"])
                    self.assertEqual(guided(write(info(q))), len(trace) <= 4)
                    if len(trace) <= 4:
                        self.assertEqual(limits["public_https"], GUIDE)
                    if len(trace) == 1:
                        return bash(
                            private + " || true\n" + wrong + " || true\n" + lookup
                        )
                    if len(trace) == 2:
                        self.assertIn(clue, data)
                        self.assertIn(target, data)
                        return bash(second + "\n" + lookup + "\n" + lookup + " || true")
                    if len(trace) == 3:
                        self.assertIn(another, data)
                        self.assertIn("timeout", data)
                        return bash(second + "\n" + lookup)
                    if len(trace) == 4:
                        self.assertIn("unlimited", data)
                        return bash("printf progress > result\nFINAL=done")
                    self.assertNotIn("public_https", limits)
                    return bash(lookup + " || true\nFINAL=local")

                p.respond = send
                first = await host.step(t)
                self.assertEqual(first.finish, "local_final", first.errors)
                self.assertEqual(trace, [public_read.UNLIMITED] * 4)
                self.assertEqual([i for i, _ in calls], [0, 1, 2, 3, 4])
                self.assertEqual(
                    [r["op"] for _, r in calls],
                    ["search", "open", "search", "open", "search"],
                )
                self.assertEqual((self.native.work / "result").read_text(), "progress")
                self.assertFalse((self.native.work / "injected").exists())
                msg = self.post("A simulated incoming turn.")
                self.assertEqual(await dm.poll(), msg)
                self.assertFalse(lease.available())
                last = await host.step(t)
                self.assertEqual(last.finish, "local_final", last.errors)
                self.assertEqual(trace, [public_read.UNLIMITED] * 4 + [0])
                self.assertEqual(len(calls), 5)
                self.assertEqual(
                    [
                        r["kind"]
                        for r in self.native.rows("h01")
                        if r.get("kind", "").startswith("h01.web.")
                    ],
                    ["h01.web.requested", "h01.web.received"] * 5,
                )

        self.drive(
            scenario,
            web_reads=4,
            paired_dm=True,
            scheduling=Scheduling(image_cognition=True),
            options={"workspace": True, "local_read_trials": True},
        )
        self.assertFalse(unsettled(replay(self.control))["action"])
        self.assertFalse(replay_h01(self.control)["faults"])
        self.assertEqual(len(calls), 5)
