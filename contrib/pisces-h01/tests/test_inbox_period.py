"""Ordinary messages through the real isolated owner, offline model and transport."""
import asyncio
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from deep_fixture import call, chat
from native import BASE
from pisces_h01.codec import Rejected
from pisces_h01.continuity.communication import literal
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.providers.increment import confirmed, read
from sandbox import managed_period as owner, period_flash, period_mail, sealed
from test_dual_vault import old_checkout, run
from test_period_mail import private_log
from test_period_vault import changes


class InputReceipts(unittest.IsolatedAsyncioTestCase):
    async def test_only_exact_repeat_may_acknowledge_same_revision(self):
        # A listener can have persisted an event while the reader has not
        # managed to advance the transport cursor. It is still no reply lease.
        revision = 1
        async def send(*args, **kwargs):
            box.ack[2].set_result(revision)
        box = SimpleNamespace(ack=None, g=SimpleNamespace(event_dm=True, id=uuid4()),
                              epoch=3, a=SimpleNamespace(port=SimpleNamespace(send=send)),
                              loop=asyncio.get_running_loop(), version=0,
                              waiting={}, inputs={}, received=0, latest=None, event_receipt=None)
        ticket = dict(instance=uuid4())
        state = dict(segment=ticket["instance"], phase="final", revision=1)
        async def arrive(t=ticket, text="First input", when=101, meta=state):
            await period_mail.Mailbox.arrived(box, uuid4(), t, text, when, meta)
        await arrive()
        await arrive()
        for change in (dict(t=dict(instance=uuid4())), dict(text="Different input"),
                       dict(when=102), dict(meta=dict(state, revision=2, phase="edited"))):
            with self.assertRaisesRegex(Rejected, "inbound_version"):
                await arrive(**change)
            self.assertIsNone(box.ack)
            self.assertEqual((box.received, box.version), (1, 1))
        revision = 2
        updated = dict(t=dict(instance=uuid4()), meta=dict(state, revision=2, phase="deleted"),
                       when=203, text="")
        await arrive(**updated)
        await arrive(**updated)
        self.assertEqual((box.received, box.version), (2, 2))
        self.assertFalse(box.latest or box.waiting or box.claimed)
        with self.assertRaisesRegex(Rejected, "inbound_version"):
            await arrive()


class InboxPeriod(unittest.TestCase):
    def test_arrival_during_flash_does_not_invoke_a_reply(self):
        self.exercise(False)

    def test_arrival_then_one_explicit_share(self):
        self.exercise(True)

    def exercise(self, share):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            slot = base/"slot"
            night = old_checkout(base)/"deploy/pisces-night"
            initial = subprocess.run([night, "--offline", slot, "--once"], env=sealed.BASE_ENV,
                                     input=b"Two boats on the lake.", capture_output=True, timeout=125)
            self.assertEqual(initial.returncode, 0, initial.stdout[-240:])
            before = private_log(slot, 1)
            guard = (slot/"guard").read_bytes()
            def launch(action):
                return run([BASE/"deploy/pisces-continuity", "--"+action, slot], None, sealed.BASE_ENV)
            root = launch("shadow")["root"]
            self.assertEqual(launch("extend-archive")["limit"], 96)
            self.assertFalse(launch("extend-image")["started"])
            simulate = owner.Window.simulation
            store = owner.offline_store
            exchange = period_flash.Service.exchange
            arrive = period_mail.Mailbox.arrived
            started = []
            seen = []
            received = asyncio.Event()
            def configure(window):
                simulate(window)
                g = window.grant
                self.assertTrue(g.managed_image and g.purpose=="synthetic")
                window.grant = replace(g, event_dm=True, coalesce_ms=0, followups=False)
            def transport(period, stack):
                fake = store(period, stack)
                original = fake.rpc
                def history(token, method, data):
                    packet, scopes = original(token, method, data)
                    if method=="conversations.history" and not started:
                        packet = dict(packet, messages=[])
                    return packet, scopes
                fake.rpc = history
                return fake
            async def accept(box, *args):
                await arrive(box, *args)
                if not share:
                    # The durable write succeeded but the cursor did not.
                    version = box.version
                    await arrive(box, *args)
                    self.assertEqual((box.received, box.version), (1, version))
                self.assertFalse(box.waiting or box.claimed or box.latest or box.leases)
                with self.assertRaisesRegex(Rejected, "event_dm_scope"):
                    box.claim(args[1], args[0])
                received.set()
            def model(raw):
                marker = read(confirmed(json.loads(raw)["messages"]))
                seen.append(marker)
                if len(seen)==1:
                    code = "printf '%s' lake > shore"
                elif len(seen)==2 and share:
                    code = literal("share", "The water is calm.")
                else:
                    code = "FINAL='The lake study continues.'"
                return chat(tools=[call("sandbox_job", code)], opaque="volatile-protocol-test")
            async def during(service, request, body, profile, opts, fence, sent, feed):
                self.assertFalse(service.external)
                service.fixture.respond = model
                async def submit():
                    await sent()
                    started.append(request)
                    await asyncio.wait_for(received.wait(), 30)
                return await exchange(service, request, body, profile, opts, fence, submit, feed)
            with (patch.object(owner.Window, "simulation", configure),
                  patch.object(owner, "offline_store", transport),
                  patch.object(period_flash.Service, "exchange", during),
                  patch.object(period_mail.Mailbox, "arrived", accept)):
                result = owner.entry("offline-owl", str(slot))
            path, = slot.glob("v2-*")
            drained = owner.read(path/"drained")
            self.assertTrue(result["ok"], drained["summary"])
            self.assertTrue(result["replay_matches"])
            self.assertFalse(result["external"] or result["charged"] or result["provider_turns"])
            self.assertFalse(result["mail"]["sent"] or result["mail"]["unknown"])
            self.assertEqual(result["mail"]["simulated"], int(share))
            self.assertEqual(result["mail"]["received"], 1)
            self.assertEqual(len(seen), 2+int(share))
            self.assertFalse(seen[0]["deltas"])
            self.assertEqual([x["content"] for x in seen[1]["deltas"] if x["source"]=="paired.dm"],
                             ["Compare the endings."])
            self.assertEqual(seen[1]["communication"]["operation"], "share")
            self.assertFalse(any(row["data"]["grant"]==drained["grant"]
                                 for row in changes(slot, 2, "reply")))
            reservations = [owner.read(p) for p in sorted(path.glob("reservation-*"))]
            self.assertEqual([x["role"] for x in reservations], ["monolith"]*len(seen))
            self.assertEqual([x["provider"] for x in reservations], ["deepseek"]*len(seen))
            self.assertEqual(len(list(path.glob("mail-attempt-*"))), int(share))
            self.assertTrue(private_log(slot,2).startswith(before))
            self.assertEqual(guard, (slot/"guard").read_bytes())
            stats = launch("status")
            self.assertTrue(stats["archived"] and not stats["unresolved"])
            self.assertEqual(stats["messages"]["reply"], 0)
            self.assertEqual(stats["messages"]["share"], int(share))
            after = launch("preflight")
            self.assertTrue(after["ready"])
            self.assertEqual((after["root"], after["continuity_digest"]), (root, result["digest"]))
