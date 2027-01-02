from concurrent.futures import Future
from contextlib import closing
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pisces.control import Control, Denied
from pisces.evidence import _fault_case, frame
from pisces.host import Host
from pisces.research import run_development_controls
from pisces.runtime import open_runtime
from pisces.semantic import SemanticError, _environment
from pisces.storage import database


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)

    def test_no_double_effect_after_replay_or_policy_epoch_change(self):
        with open_runtime(self.path) as host:
            event = frame(1)
            self.assertEqual(host.accept(event), host.accept(event))
            with self.assertRaises(ValueError):
                host.accept({**event, "value": "Wednesday"})
            action = host.prepare("reminder", 1)["action_id"]
            self.assertEqual(host.execute(action), "completed")
            host.reconcile(replay=True)
            host.control.change("pause")
            host.control.change("resume")
            self.assertEqual(host.prepare("reminder", 1)["action_id"], action)
            self.assertEqual(host.execute(action), "completed")
            self.assertEqual(host.cursor, 2)
            with closing(database(host.control.path)) as ledger:
                self.assertEqual(ledger.execute("SELECT count(*) FROM effects").fetchone()[0], 1)

    def test_gaps_block_actions_and_out_of_order_input_cannot_overwrite(self):
        with open_runtime(self.path) as host:
            host.accept(frame(2, value="Friday"))
            host.drain()
            self.assertEqual(host.gaps()[0]["highest"], 2)
            with self.assertRaises(Denied):
                host.prepare("reminder", 1)
            host.accept(frame(1, value="Wednesday"))
            host.drain()
            self.assertEqual(host.gaps(), [])
            self.assertEqual(host.state["objects"]["reminder"]["value"], "Friday")
            prepared = host.prepare("reminder", 1)["action_id"]
            host.accept(frame(3, "withdraw"))
            with self.assertRaises(Denied):
                host.execute(prepared)

    def test_scheduled_intent_waits_until_due_and_effect_is_idempotent(self):
        now = [100]
        with open_runtime(self.path, schedule_clock=lambda: now[0]) as host:
            event = {**frame(1), "schedule": {"due_at": 110, "timezone": "UTC", "recipient_ref": "test-self"}}
            host.accept(event)
            host.drain()
            action = host.prepare("reminder", 1)["action_id"]
            with self.assertRaisesRegex(Denied, "尚未到期"):
                host.execute(action)
            self.assertEqual(host.run_due(), [])
            now[0] = 110
            first = host.run_due()
            self.assertEqual(first, host.run_due())
            self.assertEqual(first[0]["action_id"], action)
            self.assertEqual(host.cursor, 2)

    def test_state_damage_and_missing_authority_fail_closed(self):
        with open_runtime(self.path) as host:
            host.accept(frame(1))
            host.drain()
            host.db.execute("UPDATE state_delta SET body='{}' WHERE cursor=1")
        with self.assertRaisesRegex(RuntimeError, "最后可信游标 0"):
            with open_runtime(self.path):
                pass
        self.assertEqual(Control(self.path).status()["mode"], "paused")
        authority = self.path / "control.sqlite3"
        authority.rename(self.path / "retained-control.sqlite3")
        with self.assertRaisesRegex(RuntimeError, "控制账本缺失"):
            Control(self.path)
        self.assertFalse(authority.exists())

    def test_only_one_state_writer_but_control_still_available(self):
        with open_runtime(self.path) as host:
            with self.assertRaisesRegex(RuntimeError, "持有写租约"):
                with open_runtime(self.path):
                    pass
            other = Control(self.path)
            other.change("revoke")
            self.assertEqual(host.status()["grade"], "D0")

    def test_actual_child_crash_boundaries(self):
        for point in ("before-state-commit", "before-sign", "after-sign", "after-effect"):
            with self.subTest(point=point):
                report = _fault_case(self.path / point, point)
                self.assertTrue(report["passed"], report)

    def test_offline_and_unapproved_scope_reject_online_consultation(self):
        with open_runtime(self.path) as runtime:
            runtime.accept(frame(1))
            runtime.drain()
            no_submit = lambda *args: self.fail("disabled consultation reached the transport")
            with self.assertRaises(Denied):
                Host(runtime, no_submit, 0, None).handle(
                    {"op": "consult", "subject_ref": "reminder", "scope": "synthetic"}
                )
            with self.assertRaises(Denied):
                Host(runtime, no_submit, 1, None).handle(
                    {"op": "consult", "subject_ref": "reminder", "scope": "private"}
                )

    def test_unrelated_event_allows_advice_and_related_update_cancels(self):
        with open_runtime(self.path) as runtime:
            def submit(callback, value, cancelled, timeout, model):
                sent.append((value, cancelled))
                future = Future()
                futures.append(future)
                return future

            sent, futures, evidence = [], [], []
            host = Host(runtime, submit, 2, None, evidence.append)
            command = {"op": "consult", "subject_ref": "reminder", "scope": "synthetic"}
            host.handle({"op": "event", "event": frame(1, value="Wednesday")})
            host.handle(command)
            host.handle({"op": "event", "event": frame(2, "observe", "other")})
            self.assertFalse(sent[0][1].is_set())
            futures[0].set_result("Wednesday")
            host.poll()
            self.assertEqual(evidence[-1]["dependencies"], {"reminder": 1})
            self.assertEqual(evidence[-1]["grade"], "D3")
            host.handle(command)
            host.handle({"op": "event", "event": frame(3, value="Friday")})
            self.assertTrue(sent[1][1].is_set())
            futures[1].set_result("Wednesday")
            host.poll()
            self.assertEqual([record["status"] for record in evidence], ["received", "stale"])
            self.assertNotIn("hypothesis", evidence[-1])
            late_ticket = evidence[-1]["ticket"]
            self.assertIsNone(runtime.receive_advice(late_ticket, "Wednesday"))
            receipt = runtime.db.execute("SELECT status FROM semantic_receipt WHERE ticket_id=?", (late_ticket,)).fetchone()
            self.assertEqual(receipt["status"], "stale")
            with self.assertRaises(Denied):
                host.handle(command)
            self.assertEqual(runtime.state["objects"]["reminder"]["value"], "Friday")

    def test_revocation_during_reply_acceptance_discards_result(self):
        with open_runtime(self.path) as runtime:
            runtime.accept(frame(1))
            runtime.drain()
            ticket, _ = runtime.ticket("reminder", 30, "synthetic", 1)
            self.assertTrue(runtime.ticket_current(ticket))
            runtime.control.change("revoke")
            self.assertEqual(runtime.finish_ticket(ticket["id"], "received", {"hypothesis": "old"}), "stale")
            row = runtime.db.execute("SELECT status, result FROM semantic_ticket").fetchone()
            self.assertEqual(tuple(row), ("stale", None))

    def test_provider_unavailable_preserves_d2_state(self):
        with open_runtime(self.path) as runtime:
            runtime.accept(frame(1))
            runtime.drain()
            events = []
            future = Future()
            future.set_exception(SemanticError("offline"))
            host = Host(runtime, lambda *args: future, 1, None, events.append)
            host.handle({"op": "consult", "subject_ref": "reminder", "scope": "synthetic"})
            host.poll()
            self.assertEqual(events[0]["grade"], "D2")
            self.assertEqual(events[0]["status"], "unavailable")
            self.assertEqual(runtime.cursor, 1)


class BoundaryTests(unittest.TestCase):
    def test_no_key_sent_to_codex_process(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "dummy", "CODEX_HOME": "auth-home", "OTHER_KEY": "dummy"}):
            env = _environment()
            self.assertEqual(env["CODEX_HOME"], "auth-home")
            self.assertNotIn("OPENAI_API_KEY", env)
            self.assertNotIn("OTHER_KEY", env)

    def test_upstream_controls_and_leak_injection(self):
        report = run_development_controls()
        total = report["F01_F06"]
        self.assertEqual(total["public_history"]["complete_groups"], 70)
        self.assertEqual(total["current_frame"]["complete_groups"], 0)
        self.assertTrue(all(report["leak_injections"].values()))
        self.assertEqual(len(report["F08"]["topologies"]), 3)
