"""Offline Terra deadline races through the real ephemeral worker and ledger."""

import asyncio
import io
import json
import socket
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from continuity_fixture import AsyncCase, invoke
from native import BASE
from test_managed_native import bash
from test_window_ladder import synthetic

from monitor.readout import refusal_label
from pisces_h01.codec import Rejected, canonical, hashed
from pisces_h01.continuity.cognitiond import needs_reconciliation
from pisces_h01.continuity.journal import replay, uuid4
from pisces_h01.continuity.ledger import (
    GenerationDrain,
    bound_receipt,
    generation_release,
)
from pisces_h01.continuity.native import Host, terminal_refusal
from pisces_h01.continuity.policy import TERRA_HOLD
from pisces_h01.continuity.providers import compat
from sandbox.period_channel import Authority, Outgoing, Port, Remote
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
    def through_channel(self, scenario, *, drain_at=None):
        before_send = drain_at in ("remote", "owner", "writer")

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

                async def drain():
                    (path / "drain").touch()
                    await asyncio.wait_for(g.drain_requested.wait(), 3)

                writes = []
                if drain_at is not None:
                    # Use the owner's actual drain signal and control socket.
                    target, method = {
                        "remote": (remote, "run"),
                        "owner": (authority, "run_one"),
                        "writer": (asyncio, "create_subprocess_exec"),
                        "ack": (Outgoing, "present"),
                    }[drain_at]
                    original = getattr(target, method)

                    async def intercept(*args, **kwargs):
                        if drain_at != "writer":
                            await drain()
                            return await original(*args, **kwargs)
                        process = await original(*args, **kwargs)
                        if args[-1] == "--simulate-compat":
                            try:
                                write = process.stdin.write

                                def observe(payload):
                                    writes.append(len(payload))
                                    return write(payload)

                                process.stdin.write = observe
                                await drain()
                            except BaseException:
                                await provider.stop(process)
                                raise
                        return process

                    barrier = patch.object(target, method, intercept)
                    barrier.start()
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
                    self.assertEqual(authority.totals, [hashed(unit["receipt"])])
                    self.assertEqual(owner.used, 1)
                    (row,) = usage_rows(path, g.grant)
                    if drain_at is not None:
                        self.assertTrue(g.draining and authority.draining)
                    if before_send:
                        self.assertEqual(len(captures), int(drain_at == "writer"))
                        self.assertEqual(writes, [])
                        if captures:
                            self.assertFalse((captures[0] / "turn.json").exists())
                        self.assertEqual(
                            unit["receipt"]["reason"], "changed_before_send"
                        )
                        self.assertEqual(unit["receipt"]["calls"], 0)
                        self.assertEqual(unit["accounting"], "withdrawn")
                        self.assertTrue(row["withdrawn"] and row["resolved"])
                        self.assertFalse(unit.get("presented") or g.ledger.pending())
                        self.assertFalse(needs_reconciliation(j))
                        self.assertEqual(g.ledger.remaining(), g.grant.calls - 1)
                        self.assertEqual(j.checksum(), replay(self.control).checksum())
                    else:
                        self.assertEqual(unit["receipt"]["reason"], "idle_timeout")
                        self.assertEqual(len(captures), 1)
                        self.assertTrue((captures[0] / "interrupt.json").is_file())
                        known = scenario == "completed"
                        self.assertEqual(row["resolved"], known)
                        self.assertEqual(
                            authority.draining, drain_at == "ack" or not known
                        )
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
                    if drain_at is not None:
                        barrier.stop()
                    serving.cancel()
                    await asyncio.gather(serving, return_exceptions=True)
                    await remote.close()
                    await asyncio.gather(a.close(), b.close())

        self.drive(run, inactivity_ms=5000 if before_send else 1000)

    def test_drain_in_scheduled_adapter_withdraws_before_submit(self):
        self.through_channel("completed", drain_at="remote")

    def test_drain_after_submit_before_provider_start_never_opens_worker(self):
        self.through_channel("completed", drain_at="owner")

    def test_drain_during_route_preparation_never_starts_worker(self):
        async def run(j, tid, g, p):
            provider = compat.Ephemeral(g.grant, {}, None)
            g.providers["codex"] = provider
            request = invoke(tid)
            request.native["system"] = (
                (BASE / "thinkers/continuous/shellm.md").read_text().rstrip("\n")
            )
            loop = asyncio.get_running_loop()

            def route(*args):
                # Route setup runs on a worker thread.
                asyncio.run_coroutine_threadsafe(g.drain(), loop).result(timeout=5)
                return ["synthetic"]

            provider.command = route
            with patch.object(
                asyncio, "create_subprocess_exec", new_callable=AsyncMock
            ) as spawn:
                spawn.side_effect = AssertionError("unexpected worker")
                out = await asyncio.wait_for(g.submit(request), 10)
                spawn.assert_not_awaited()
            self.assertTrue(g.draining)
            self.assertEqual(out.receipt.calls, 0)
            self.assertFalse(out.usable or g.ledger.pending())
            self.assertEqual(j.get("unit", out.id).data["accounting"], "withdrawn")
            self.assertEqual(g.ledger.remaining(), g.grant.calls - 1)
            self.assertEqual(j.checksum(), replay(self.control).checksum())

        self.drive(run)

    def test_drain_after_worker_start_prevents_frame_write(self):
        self.through_channel("completed", drain_at="writer")

    def test_drain_after_frame_write_keeps_metered_terminal(self):
        self.through_channel("completed", drain_at="ack")

    def test_drain_after_frame_write_cannot_refund_missing_terminal(self):
        self.through_channel("ack_only", drain_at="ack")

    def test_cannot_release_terra_hold_without_exact_withdrawal_and_witness(self):
        async def run(j, tid, g, p):
            inv = invoke(tid)
            packet, _ = g.compiler.compile(
                inv, g.sessions.bind(inv), uuid4(), g.ledger.remaining()
            )
            receipt = bound_receipt(
                packet,
                "rejected",
                reason="changed_before_send",
                activity=None,
                usage=None,
                calls=0,
            )
            for case, changes in (
                ("no_witness", {}),
                ("different_request", {}),
                ("different_generation", {"generation": receipt.generation + 1}),
                ("unconfirmed", {"remote_end": False}),
                ("has_output", {"response": "late"}),
                ("boolean", {"calls": False}),
                ("has_retries", {"retries": 1}),
                ("has_protocol", {"protocol": {"usage_basis": "ephemeral"}}),
            ):
                with self.subTest(case=case):
                    records = []
                    owner = Authority.__new__(Authority)
                    owner.grant, owner.controls = g.grant, g.controls
                    owner.p = SimpleNamespace(
                        used=1, record=lambda key, value, log=records: log.append(key)
                    )
                    owner.mail = None
                    owner.port = SimpleNamespace(send=AsyncMock())
                    owner.observer = SimpleNamespace(enabled=False)
                    owner.tokens, owner.totals = TERRA_HOLD, []
                    owner.draining = True

                    async def forged(_, item, *, case=case, changes=changes):
                        if case != "no_witness":
                            with self.assertRaises(GenerationDrain):
                                generation_release(item)
                        if case == "different_request":
                            item.generation_drained = ("foreign",)
                        return replace(receipt, **changes)

                    owner.providers = {
                        "codex": SimpleNamespace(profile=p.profile, run=forged)
                    }
                    item = owner.active = Outgoing(owner, packet)
                    with self.assertRaisesRegex(Rejected, "withdrawal_denied"):
                        await owner.run_one(item)
                    self.assertEqual(owner.tokens, TERRA_HOLD)
                    self.assertFalse(records or owner.totals)
                    owner.port.send.assert_not_awaited()

        self.drive(run)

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
