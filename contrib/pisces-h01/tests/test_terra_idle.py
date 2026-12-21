"""Offline Terra deadline races through the real ephemeral worker and ledger."""

import asyncio
import io
import json
import socket
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from continuity_fixture import AsyncCase, invoke
from native import BASE
from test_managed_native import bash
from test_window_ladder import synthetic

from monitor.readout import refusal_label
from pisces_h01.codec import Rejected, canonical, hashed
from pisces_h01.continuity.cognitiond import needs_reconciliation
from pisces_h01.continuity.native import Host, terminal_refusal
from pisces_h01.continuity.providers import compat
from sandbox.period_channel import Authority, Port, Remote
from sandbox.period_status import usage_rows


def idle_service(directory, scenario, captures):
    prepare = synthetic(
        directory, [bash("touch forbidden"), bash("FINAL='fresh turn'")], captures
    )

    def command():
        args = prepare()
        if len(captures) == 1:
            path = captures[0] / "synth.json"
            path.write_text(
                canonical(dict(json.loads(path.read_text()), on_interrupt=scenario))
            )
        return args

    return dict(namespace=command)


class Clock(unittest.TestCase):
    def test_deadline_and_one_shot_interrupt(self):
        def client():
            process = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO())
            rpc = compat.Client(process, None, None, None)
            rpc.thread, rpc.turn = "first", "second"
            rpc.started = 1
            rpc.notified = True
            rpc.phase = "response"
            return rpc

        now = int(time.monotonic() * 1000)
        for changes in (
            dict(started=0),
            dict(notified=False),
            dict(turn=None),
            dict(complete=True),
            dict(retries=1),
        ):
            worker = client()
            vars(worker).update(changes)
            worker.finish_idle(now + 2000)
            self.assertFalse(worker.p.stdin.getvalue())
        worker = client()
        worker.finish_idle(now - 1)
        self.assertFalse(worker.p.stdin.getvalue())
        worker = client()
        worker.finish_idle(now + 2000)
        worker.finish_idle(now + 2000)
        command = json.loads(worker.p.stdin.getvalue())
        self.assertEqual(command["method"], "turn/interrupt")
        self.assertEqual(command["params"], dict(threadId="first", turnId="second"))
        self.assertFalse(worker.complete)


class Idle(AsyncCase):
    def through_channel(self, scenario):
        async def run(j, t, g, p):
            captures = []
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)

                def record(name, data):
                    with (path / name).open("x") as f:
                        f.write(canonical(data))
                    (path / name).chmod(0o600)

                probe = idle_service(path, scenario, captures)
                provider = compat.Ephemeral(g.grant, probe, None)
                owner = SimpleNamespace(
                    active=True,
                    real=False,
                    path=path,
                    control=path,
                    info=dict(instance=j.instance),
                    requests=g.grant.calls,
                    used=0,
                    left=lambda: 60,
                    cause=lambda: "",
                    record=record,
                )
                a, b = await asyncio.gather(
                    *(Port.connect(s) for s in socket.socketpair())
                )
                remote = Remote(a, p.profile)
                remote.gate = g
                g.providers["codex"] = remote
                g.mirror = remote.reserve
                remote.listener = asyncio.create_task(remote.listen())
                authority = Authority(
                    owner,
                    b,
                    g.grant,
                    provider,
                    dict(epoch=j.epoch - 1, root=j.control.root),
                )
                serving = asyncio.create_task(authority.serve())
                try:
                    request = invoke(t)
                    request.native["system"] = (
                        (BASE / "thinkers/continuous/shellm.md")
                        .read_text()
                        .rstrip("\n")
                    )
                    out = await asyncio.wait_for(g.submit(request), 7)
                    self.assertFalse(out.usable)
                    self.assertIsNone(out.receipt.response)
                    unit = j.get("unit", out.id).data
                    self.assertEqual(unit["receipt"]["reason"], "idle_timeout")
                    self.assertEqual(authority.totals, [hashed(unit["receipt"])])
                    self.assertEqual(len(captures), 1)
                    self.assertEqual(owner.used, 1)
                    self.assertTrue((captures[0] / "interrupt.json").is_file())
                    (row,) = usage_rows(path, g.grant)
                    known = scenario == "completed"
                    self.assertEqual(row["resolved"], known)
                    self.assertEqual(authority.draining, not known)
                    self.assertEqual(bool(g.ledger.pending()), not known)
                    self.assertEqual(needs_reconciliation(j), not known)
                    self.assertEqual(terminal_refusal(unit), known)
                    # Cross another notification after the matching proof.
                    await a.send("interrupt", request=out.id, idle=True)
                    await a.send(
                        "closed", grant=g.grant.id, proof=[hashed(unit["receipt"])]
                    )
                    await asyncio.wait_for(asyncio.shield(serving), 3)
                    self.assertEqual(owner.used, 1)
                finally:
                    serving.cancel()
                    await asyncio.gather(serving, return_exceptions=True)
                    await remote.close()
                    await asyncio.gather(a.close(), b.close())

        self.drive(run, inactivity_ms=1000)

    def test_owner_and_gateway_agree_after_idle_completion(self):
        self.through_channel("completed")

    def test_owner_and_gateway_preserve_the_unmetered_hold(self):
        self.through_channel("ack_only")

    def test_deadline_keeps_only_a_verified_metered_terminal(self):
        async def run(j, t, g, p):
            captures = []
            with tempfile.TemporaryDirectory() as tmp:
                probe = idle_service(Path(tmp), "completed", captures)
                g.providers["codex"] = compat.Ephemeral(g.grant, probe, None)
                async with Host(g, self.native) as host:
                    step = await host.step(t)
                    (first,) = [x.data for x in j.items("unit").values()]
                    receipt = first["receipt"]
                    self.assertEqual(
                        (first["state"], receipt["reason"]),
                        ("rejected", "idle_timeout"),
                    )
                    self.assertTrue(terminal_refusal(first))
                    self.assertEqual(
                        refusal_label(receipt, first["receive"]),
                        "provider_idle_timeout",
                    )
                    for changes in (
                        dict(elapsed_ms=50),
                        dict(mode="tools"),
                        dict(presented=None),
                        dict(accounting="unknown"),
                        dict(role="responder"),
                    ):
                        self.assertFalse(terminal_refusal(dict(first, **changes)))
                    for changes in (
                        dict(usage=None),
                        dict(retries=1),
                        dict(protocol={}),
                        dict(protocol=dict(receipt["protocol"], tail=None)),
                        dict(remote_end=False),
                        dict(harness_end=False),
                        dict(activity_hash=None),
                        dict(result_hash="f" * 64),
                    ):
                        self.assertFalse(
                            terminal_refusal(
                                dict(first, receipt=dict(receipt, **changes))
                            )
                        )
                    self.assertEqual(
                        receipt["usage"], dict(in_tok=202, out_tok=83, think_tok=12)
                    )
                    self.assertEqual(
                        (step.finish, step.code, step.errors),
                        ("proposal_rejected", 0, []),
                    )
                    self.assertEqual(len(captures), 1)
                    self.assertTrue((captures[0] / "interrupt.json").is_file())
                    self.assertFalse(j.items("action"))
                    self.assertFalse(g.ledger.pending())
                    self.assertFalse((self.native.work / "forbidden").exists())
                    self.assertEqual((await host.step(t)).finish, "local_final")
                    self.assertEqual(len(captures), 2)

        self.drive(run, inactivity_ms=1000, options=dict(workspace=True))

    def unresolved(self, scenario):
        async def run(j, t, g, p):
            captures = []
            with tempfile.TemporaryDirectory() as tmp:
                probe = idle_service(Path(tmp), scenario, captures)
                g.providers["codex"] = compat.Ephemeral(g.grant, probe, None)
                request = invoke(t)
                request.native["system"] = (
                    (BASE / "thinkers/continuous/shellm.md").read_text().rstrip("\n")
                )
                out = await g.submit(request)
                self.assertEqual(out.receipt.reason, "idle_timeout")
                self.assertFalse(out.receipt.remote_end)
                self.assertTrue(out.receipt.harness_end)
                self.assertIsNone(out.receipt.response)
                self.assertFalse(out.usable)
                self.assertEqual(set(g.ledger.pending()), {out.id})
                self.assertTrue((captures[0] / "interrupt.json").exists())
                with self.assertRaisesRegex(Rejected, "reconciliation_required"):
                    await g.submit(invoke(t))
                self.assertEqual(len(captures), 1)

        self.drive(run, inactivity_ms=1000)

    def test_ack_cannot_settle_the_turn(self):
        self.unresolved("ack_only")

    def test_unmetered_cannot_settle_the_turn(self):
        self.unresolved("unmetered")

    def test_local_interruption_does_not_prove_remote_end(self):
        self.unresolved("interrupted")

    def test_foreign_completion_is_not_ours(self):
        self.unresolved("foreign")

    def test_silence_is_bounded(self):
        self.unresolved("silent")

    def test_unrelated_usage_is_not_transferable(self):
        self.unresolved("wrong_meter")

    def test_conflicting_ids_never_settle_the_turn(self):
        self.unresolved("contradictory")

    def test_a_decreasing_meter_is_inconclusive(self):
        self.unresolved("decreasing")
