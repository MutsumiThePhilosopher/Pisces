"""Exercise real Headlong dispatch, SQLite recovery and local model decisions."""

from archive_fixture import needs_fixture
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest

from adaptation_replay import experiment as adaptation_experiment
from attention_replay import experiment as workspace_experiment, seed as seed_workspace
from duplex_replay import experiment as duplex_experiment
from file_replay import experiment as file_experiment
from ledger import Ledger, SOURCES
from prediction_replay import HISTORIES, NOW, event, experiment, seed
from projection import AuditProjection
from runtime import Controller, PROFILE, RunOptions, request
from shadow_memory import ShadowMemory
from shadow_replay import GROUPS, experiment as shadow_experiment, stage as stage_shadow, submit as submit_shadow
from storage_replay import experiment as storage_experiment
from timing_replay import LATE_HISTORY, experiment as timing_experiment, seed as seed_timing
from world_replay import experiment as world_experiment

EVIDENCE = None


class Instance:
    def __init__(self, state):
        self.state = state
        self.process = None

    def ask(self, command, **fields):
        return request(self.state / "control.sock", {"command": command, **fields})

    def wait(self, condition, *, timeout=18):
        deadline = time.monotonic() + timeout
        recent = None
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise AssertionError(f"Pisces exited with {self.process.returncode}: {self.diagnostics()}")
            try:
                recent = self.ask("status")
            except (OSError, ValueError):
                time.sleep(.1)
                continue
            result = condition(recent)
            if result:
                return result
            time.sleep(.1)
        raise AssertionError(f"Expected state did not arrive: {recent}\n{self.diagnostics()}")

    def diagnostics(self):
        output = sorted((self.state / "run" / "logs").glob("*.log")) + [self.state / "launcher.log"]
        return "\n".join(path.read_text()[-3000:] for path in output if path.exists())

    def start(self, model="script", *, replay=False, predictor="table", policy="baseline", attention="fixed", timing="fixed",
              interrupt="settlement", file_workbench=None, file_budget=None, projection="sync", idle_study=False, autobiography=False,
              study_reserve_mib=None, study_memory_mib=None, idle_choice=False, follow_review=False, file_confirmations=False):
        self.state.mkdir(mode=0o700, exist_ok=True)
        with (self.state / "launcher.log").open("a") as log:
            args = [sys.executable, PROFILE / "runtime.py", "--state", self.state, "run", "--model", model]
            args += ["--predictor", predictor, "--policy", policy, "--attention", attention, "--timing", timing,
                     "--interrupt", interrupt, "--projection", projection]
            if file_confirmations:
                args.append("--file-confirmations")
            if autobiography:
                args.append("--autobiography")
            if follow_review:
                args.append("--follow-review")
            if idle_choice:
                args.append("--idle-choice")
            if idle_study:
                args.append("--idle-study")
            if study_memory_mib is not None:
                args += ["--study-memory-mib", str(study_memory_mib)]
            if study_reserve_mib is not None:
                args += ["--study-reserve-mib", str(study_reserve_mib)]
            if replay:
                args.append("--replay")
            if file_workbench is not None:
                args += ["--file-workbench", file_workbench]
            if file_budget is not None:
                args += ["--file-budget", str(file_budget)]
            self.process = subprocess.Popen(args, stdout=log, stderr=log)
        return self.wait(lambda state: state)

    def kill(self):
        self.process.kill()
        self.process.wait(timeout=10)

    def close(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=30)

    def event(self, kind, event_id, value, *, subject="meeting", version=1, visible_to=None):
        event = {"id": event_id, "kind": kind, "source": SOURCES[kind], "at": int(time.time()),
                 "version": version, "visible_to": visible_to or ["pisces"], "subject": subject, "value": value}
        return self.ask("event", event=event)

    def candidate(self, **expected):
        return self.wait(lambda s: next((c for c in s["candidates"]
                                        if all(c[k] == v for k, v in expected.items())), None))

    def receipt(self, candidate):
        return self.wait(lambda s: next((r for r in s["receipts"] if r["candidate"] == candidate["id"]), None))

    def trace(self):
        path, = (self.state / "trajectories").glob("*/trajectory.jsonl")
        return [json.loads(line) for line in path.read_text().splitlines()]

    def backup(self):
        destination = self.state / "restored.sqlite3"
        with sqlite3.connect(f"file:{self.state / 'control.sqlite3'}?mode=ro", uri=True) as source:
            with sqlite3.connect(destination) as restored:
                source.backup(restored)
        return destination


@contextmanager
def instance(name):
    with tempfile.TemporaryDirectory(prefix="pisces-test-") as temp:
        state = EVIDENCE / name if EVIDENCE else Path(temp)
        runner = Instance(state)
        try:
            yield runner
        finally:
            runner.close()


class ReplayTests(unittest.TestCase):
    @needs_fixture("attention-transfer.json", "document-exploration.json", "ps15-sweep.json")
    def test_idle_study_advances_after_hard_restart(self):
        with instance("idle-study") as run:
            run.start(idle_study=True)
            first = run.wait(lambda s: s["studies"])
            self.assertEqual(len(first), 1)
            self.assertEqual(first[0]["replication"]["trials"], 128)
            run.kill()
            run.start(idle_study=True)
            second = run.wait(lambda s: s["studies"] if len(s["studies"]) == 2 else None)
            self.assertEqual(second[1], first[0])
            self.assertNotEqual(second[0]["digest"], first[0]["digest"])
            run.kill()
            self.assertNotIn("studies", run.start())

    def test_change_aware_query_preserves_short_baseline(self):
        with instance("follow-shift") as run:
            run.start(replay=True)
            now = int(time.time())
            run.event("follow_scope", "grant", dict(topic="garden", signal="allowed"))
            run.event("follow_source", "online", dict(topic="garden", signal="online"))
            # Recent gaps 60, 60, 240 overlap the older 240-second rhythm.
            for i, age in enumerate((1170, 930, 690, 450, 390, 330, 90), 1):
                run.ask("event", event=dict(kind="follow_arrival", source="workbench", subject="meeting",
                        at=now - age, id=f"arrival-{i}", version=i, visible_to=["pisces"],
                        value=dict(topic="garden", signal="arrival")))
            self.assertIsNotNone(run.ask("follow-up")["task"])
            command = [sys.executable, PROFILE / "runtime.py", "--state", run.state,
                       "follow-up", "--strategy", "change-aware"]
            view = json.loads(subprocess.check_output(command))
            self.assertIsNone(view["task"])
            self.assertEqual(view["states"][0]["expected"], now + 90)
            self.assertIsNotNone(run.ask("follow-up")["task"])
            with self.assertRaises(ValueError):
                run.ask("follow-up", strategy="long")
            run.event("follow_scope", "withdraw", dict(topic="garden", signal="revoked"), version=2)
            self.assertEqual(run.ask("follow-up", strategy="change-aware")["states"][0]["recall"], [])

    def test_follow_up_survives_restart_and_respects_scope(self):
        with instance("follow-up") as run:
            run.start(replay=True)
            now = int(time.time())

            def post(kind, signal, version, *, topic="garden", subject="cedar", at=now,
                     audience="pisces", source=None):
                stream = "follow_" + kind
                event_id = f"{subject}-{topic}-{kind}-{signal}-{version}-{audience}"
                return run.ask("event", event=dict(
                    kind=stream, source=source or SOURCES[stream], version=version, at=at,
                    visible_to=[audience], id=event_id, subject=subject,
                    value=dict(topic=topic, signal=signal)))["status"]

            def proposal():
                return run.ask("follow-up")["task"]

            def seed_history(topic):
                for i in range(3):
                    post("arrival", "arrival", i + 1, topic=topic, at=now - 500 + 90 * i)

            seed_history("garden")
            self.assertIsNone(proposal())
            self.assertEqual(post("scope", "allowed", 1, audience="peer"), "out_of_scope")
            with self.assertRaises(ValueError):
                post("scope", "allowed", 1, source="workbench")
            with self.assertRaises(ValueError):
                post("arrival", "arrival", 4, at=now + 3600)
            post("source", "online", 1)
            self.assertIsNone(proposal())
            post("scope", "allowed", 1)
            expected = {"kind": "check_in", "key": ["cedar", "garden"]}
            self.assertEqual(proposal(), expected)
            post("source", "offline", 3)
            self.assertEqual(post("source", "online", 2), "old_version")
            self.assertIsNone(proposal())
            post("source", "online", 4)
            self.assertEqual(proposal(), expected)
            post("receipt", "delivered", 1)
            self.assertEqual(post("receipt", "delivered", 1), "duplicate")
            self.assertIsNone(proposal())
            seed_history("music")
            post("scope", "allowed", 1, topic="music")
            post("source", "online", 1, topic="music")
            self.assertEqual(proposal()["key"], ["cedar", "music"])
            post("scope", "declined", 2, topic="music")
            post("scope", "allowed", 3, topic="music")
            run.kill()
            run.start(replay=True)
            result = run.ask("follow-up")
            self.assertIsNone(result["task"])
            self.assertEqual([s["status"] for s in result["states"]], ["already_contacted", "blocked"])
            self.assertEqual(result["states"][1]["recall"], [])
            self.assertEqual(run.ask("status")["effects"], [])

    def test_async_projection_retries_after_error_without_skipping_committed_rows(self):
        with tempfile.TemporaryDirectory(prefix="pisces-projection-test-") as temp:
            path = Path(temp) / "control.sqlite3"
            ledger = Ledger(path)
            status = []

            def append(row):
                status.append(row["seq"])
                if len(status) == 1:
                    raise OSError("simulated trajectory failure")

            projection = AuditProjection(path, 0, append)
            try:
                with self.assertRaisesRegex(OSError, "simulated trajectory failure"):
                    projection.schedule(1, wait=True)
                self.assertEqual(projection.status(1)["projected_seq"], 0)
                ledger.ingest(event("note", "pending", {"text": "Committed before publication."}))
                projection.schedule(2, wait=True)
                self.assertEqual(status, [1, 1, 2])
                self.assertEqual(projection.status(2)["projected_seq"], 2)
            finally:
                projection.close()
                ledger.db.close()

    def test_async_ingress_survives_kill_and_rebuilds_the_headlong_projection(self):
        with instance("async-ingress") as run:
            run.start(projection="async")
            for version in range(1, 9):
                result = run.event("note", f"durable-{version}", {"text": "A note."}, version=version)
                self.assertEqual(result["status"], "applied")
            run.kill()
            state = run.start()
            self.assertEqual(state["epoch"], 2)
            self.assertEqual(state["notes"][0]["id"], "durable-8")
            projected = [row for row in run.trace() if row.get("source") == "pisces-ledger"]
            seqs = [row["audit_seq"] for row in projected]
            self.assertEqual(seqs, list(range(1, len(seqs) + 1)))
            self.assertEqual(sum(row["kind"] == "event" and '"id":"durable-' in row["content"] for row in projected), 8)

    def test_async_settlement_requires_its_prediction_but_ignores_later_projection_backlog(self):
        with tempfile.TemporaryDirectory(prefix="pisces-projection-settle-") as temp:
            state = Path(temp)
            controller = Controller(state, RunOptions(model="script", replay=True, file_workbench="keyed"))
            now = int(time.time())

            def ask(command, **fields):
                return controller.handle({"command": command, **fields})

            def propose(action):
                ticket = ask("snapshot", trigger="timer")["ticket"]
                return ask("propose", ticket=ticket, decision={"action": action, "model": "script", "reason": "test"})

            def append(row):
                if row["kind"] == "event" and json.loads(row["body"])["id"] == "unpublished":
                    raise OSError("unrelated projection blocked")
                controller.append_audit(row)

            controller.projector = AuditProjection(state / "control.sqlite3", 0, append)
            try:
                seed(controller.ledger, (), label="Friday", now=now)
                ask("event", event=event("grant", "continue-grant", {"action": "continue", "allowed": True}, at=now))
                check = propose("check")
                self.assertEqual(ask("settle", candidate=check["id"])["observed"], "confirmation_missing")
                pending = propose("continue")
                controller.project(wait=True)
                ask("event", event=event("note", "unpublished", {"text": "A later independent note."}, at=now))
                ask("event", event=event("grant", "revoke", {"action": "continue", "allowed": False}, version=2, at=now))
                self.assertEqual(ask("settle", candidate=pending["id"])["reason"], "revoked_or_ungranted")
                self.assertEqual(controller.gateway.signout_count(), 0)

                ask("event", event=event("expectation", "next", {"label": "Later", "due": now - 1}, version=2, at=now))
                new_check = propose("check")
                with self.assertRaisesRegex(OSError, "unrelated projection blocked"):
                    ask("settle", candidate=new_check["id"])
                self.assertIsNone(controller.ledger.receipt(new_check["id"]))
            finally:
                controller.projector.close()
                controller.ledger.db.close()

    def test_drift_updates_use_verified_probe_feedback_and_preserve_blind_spot(self):
        result = adaptation_experiment()
        for policies in result["seeds"].values():
            self.assertEqual(policies["adaptive"]["phases"]["restored"]["probes"], 0)
            self.assertGreater(policies["refresh"]["phases"]["restored"]["forced_probes"], 0)
            self.assertLess(policies["refresh"]["phases"]["drift"]["probes"], policies["frozen"]["phases"]["drift"]["probes"])
            for run in policies.values():
                for row in run["rows"]:
                    self.assertLessEqual(sum(step["action"] == "probe" for step in row["steps"]), 1)
                    if row["verified_signal"] is None:
                        self.assertEqual(row["prior_accuracy"], row["next_accuracy"])

    def test_sqlite_page_limit_blocks_signout_and_recovers_effect_after_receipt_failure(self):
        with tempfile.TemporaryDirectory(prefix="pisces-storage-test-") as directory:
            result = storage_experiment(Path(directory))
        reader = result["reader"]
        self.assertEqual(reader["before_reader"], reader["during_reader"])
        self.assertEqual(reader["visible_to_writer"], reader["restored_rows"])
        self.assertEqual(reader["checkpoint_while_pinned"][0], 1)
        self.assertGreater(reader["retained_wal_bytes"], 0)
        self.assertEqual((reader["released_wal_bytes"], reader["backup_integrity"]), (0, "ok"))
        signout = result["full_on_signout"]
        self.assertEqual(signout["sqlite_error"], "SQLITE_FULL")
        self.assertEqual((signout["after_failure"]["signouts"], signout["after_failure"]["files"]), (0, 0))
        receipt = result["full_on_receipt"]
        self.assertEqual(receipt["sqlite_error"], "SQLITE_FULL")
        self.assertEqual((receipt["after_failure"]["files"], receipt["after_failure"]["receipts_recorded"]), (1, 0))
        self.assertEqual((receipt["after_recovery"]["dispatch_attempts"], receipt["after_recovery"]["receipts_consumed"]), (1, 1))

    def test_stop_can_acknowledge_without_writing_the_trajectory(self):
        controller = Controller.__new__(Controller)
        controller.stop = False

        def disk_full():
            raise OSError("trajectory storage unavailable")

        controller.project = disk_full
        self.assertEqual(controller.handle({"command": "stop"}), {"status": "stopping"})
        self.assertTrue(controller.stop)

    def test_file_effect_crashes_keep_signouts_effects_and_receipts_separate(self):
        with tempfile.TemporaryDirectory(prefix="pisces-file-test-") as directory:
            cases = file_experiment(Path(directory))["scenarios"]
        self.assertEqual(cases["before_signout"]["after_repeat"]["signouts"], 0)
        self.assertEqual(cases["before_signout"]["repeat"]["reason"], "old_epoch")
        for name in ("keyed_replay", "keyed_reconcile", "query_reconcile", "recorded_unconsumed", "committed_before_reply"):
            with self.subTest(name=name):
                final = cases[name]["after_repeat"]
                self.assertEqual((final["signouts"], final["dispatch_attempts"], final["files"], final["receipts_consumed"]),
                                 (1, 1, 1, 1))
        self.assertEqual(cases["keyed_reconcile"]["before"]["receipts_recorded"], 0)
        self.assertEqual(cases["recorded_unconsumed"]["before"]["received_unconsumed"], 1)
        self.assertEqual(cases["query_unknown"]["after_repeat"]["unknown"], 1)
        self.assertEqual(cases["query_late"]["after_repeat"]["receipts_consumed"], 1)
        self.assertEqual(cases["query_late"]["after_repeat"]["dispatch_attempts"], 0)
        self.assertEqual(cases["query_late"]["current_expectation"], "monday")
        self.assertEqual(cases["expired_key"]["repeat"]["reason"], "file_key_window_expired")
        self.assertEqual(cases["revoked_after_signout"]["repeat"]["reason"], "revoked_or_ungranted")
        self.assertEqual(cases["foreign_witness"]["repeat"]["reason"], "file_lookup_uncertain")
        for name in ("draft_only", "budget_exhausted", "paused"):
            self.assertEqual(cases[name]["after"]["signouts"], 0)
        self.assertTrue(cases["paused"]["settings_after_restart"]["paused"])

    def test_file_workbench_completes_through_the_headlong_controller(self):
        with instance("file-workbench") as run:
            run.start(replay=True, file_workbench="keyed", file_budget=1)
            for action in ("check", "continue"):
                run.event("grant", f"grant-{action}", {"action": action, "allowed": True})
            run.event("health", "healthy", {"healthy": True})
            run.event("expectation", "friday", {"label": "Friday", "due": int(time.time()) - 1})
            check = run.candidate(action="check", expectation="friday")
            self.assertEqual(run.ask("settle", candidate=check["id"])["observed"], "confirmation_missing")
            candidate = run.candidate(action="continue", expectation="friday")
            receipt = run.ask("settle", candidate=candidate["id"])
            self.assertEqual(receipt["observed"], "backup_prepared")
            run.kill()
            state = run.start(replay=True)
            self.assertEqual(state["file_workbench"]["budget"], 1)
            self.assertEqual(state["file_workbench"]["run_id"], receipt["run_id"])
            self.assertEqual(run.ask("settle", candidate=candidate["id"]), receipt)
            self.assertEqual(len(list((run.state / "file-effects").glob("*.json"))), 1)
            self.assertEqual(state["file_workbench"]["signouts"][0]["attempts"], 1)

    def test_counterfactual_planning_probes_selectively_and_respects_budget(self):
        result = world_experiment()
        self.assertTrue(result["fork_check"]["initial_state_unchanged"])
        regimes = result["regimes"]
        for name in ("noise", "source-down", "already-confident"):
            self.assertEqual(regimes[name]["arms"]["learned-depth-3"]["probe_count"], 0)
        drift = regimes["rule-shift"]["arms"]
        self.assertGreater(drift["learned-depth-3"]["cost_mean"], drift["direct"]["cost_mean"])
        prepared = regimes["needs-preparation"]["arms"]
        self.assertEqual(prepared["learned-depth-2"]["prepare_count"], 0)
        deep = prepared["learned-depth-3"]
        self.assertEqual(deep["prepare_count"], deep["trials"])
        self.assertLess(deep["cost_mean"], prepared["direct"]["cost_mean"])
        self.assertTrue(all(len(case["steps"]) <= 3 for case in deep["cases"]))

    def test_duplex_delivers_ingress_and_cancels_only_relevant_work(self):
        with tempfile.TemporaryDirectory(prefix="pisces-duplex-test-") as directory:
            result = duplex_experiment(Path(directory))["arms"]
        settlement = result["settlement-related"]
        self.assertEqual(settlement["receipt"]["reason"], "changed_dependency")
        self.assertEqual(settlement["effects"], [])
        early = result["early-related"]
        self.assertTrue(early["incoming_before_worker_exit"])
        self.assertTrue(early["cancelled"])
        self.assertEqual((early["worker_result"], early["old_candidates"], early["effects"]), ("cancelled", 0, []))
        unrelated = result["early-unrelated"]
        self.assertTrue(unrelated["incoming_before_worker_exit"])
        self.assertEqual(unrelated["worker_result"], "completed")
        self.assertEqual(unrelated["effects"], [{"expectation": "old", "action": "check"}])

    def test_early_mode_can_run_the_normal_local_model(self):
        with instance("early-local-model") as run:
            run.start("local-language", interrupt="early")
            quiet = run.candidate(action="rest", trigger="startup")
            self.assertEqual(run.receipt(quiet)["status"], "applied")
            self.assertFalse(any(row.get("kind") == "model_error" for row in run.trace()))

    def test_learned_timing_schedules_a_native_followup(self):
        with instance("scheduled-review") as run:
            run.state.mkdir(mode=0o700, exist_ok=True)
            ledger = Ledger(run.state / "control.sqlite3")
            try:
                seed_timing(ledger, LATE_HISTORY, due=int(time.time()) - 10)
            finally:
                ledger.db.close()
            run.start(timing="hazard")
            waiting = run.candidate(expectation="current", trigger="startup", action="rest")
            self.assertLess(waiting["timing"]["p_missing"], .65)
            checked = run.candidate(expectation="current", trigger="timer", action="check")
            self.assertGreater(checked["timing"]["p_missing"], .65)
            self.assertEqual(run.receipt(checked)["status"], "applied")

    def test_timing_distinguishes_late_missing_and_censored_events(self):
        cases = timing_experiment()["cases"]
        self.assertEqual(cases["on_time"]["hazard"]["checks"], [])
        self.assertEqual(cases["delayed"]["fixed"]["checks"], [0])
        self.assertEqual(cases["delayed"]["hazard"]["checks"], [])
        self.assertEqual(cases["missing"]["hazard"]["checks"], [0])
        self.assertEqual(cases["rule_shift"]["hazard"]["checks"], [15])
        outage = cases["source_down"]["hazard"]
        self.assertEqual(outage["checks"], [])
        self.assertEqual(outage["frames"][0]["timing"]["state"], "unknown")
        censored = cases["censored_history"]["hazard"]["frames"][0]["timing"]
        self.assertEqual(censored["censored"], 1)
        self.assertNotIn("prior-1", {window["event"] for window in censored["support"]})

    def test_shadow_reversal_preserves_failure_and_rolls_back(self):
        result = shadow_experiment()
        frozen, written = (result["arms"][arm] for arm in ("frozen", "shadow_write"))
        self.assertEqual((frozen[0]["choice"], written[0]["choice"]), ("check", "rest"))
        self.assertTrue(written[1]["correct"])
        self.assertFalse(written[2]["correct"])
        self.assertEqual(result["arms"]["rollback"], frozen)
        self.assertEqual(result["updates_after_fork"], 4)
        self.assertGreater(result["correct_by_arm"]["scoped_notes"], result["correct_by_arm"]["shadow_write"])

    def test_shadow_residual_leaves_neighbors_bit_identical(self):
        result = shadow_experiment()
        frozen, adapted = (result["arms"][arm] for arm in ("frozen", "subject_residual"))
        self.assertEqual(frozen[1:], adapted[1:])
        self.assertTrue(adapted[0]["correct"])
        self.assertEqual(result["arms"]["subject_residual_rollback"], frozen)
        self.assertFalse(result["unseen_group_shift"]["subject_residual"][0]["correct"])
        self.assertTrue(result["unseen_group_shift"]["shared_write"][0]["correct"])

    def test_shadow_requires_applied_feedback_and_intact_checkpoint(self):
        ledger = Ledger(":memory:")
        try:
            memory = ShadowMemory(GROUPS)
            stage_shadow(ledger, "alder", 1, True, NOW)
            pending = submit_shadow(ledger, "check", NOW)
            with self.assertRaisesRegex(ValueError, "adjudicated"):
                memory.update(ledger, pending["id"])
            ledger.ingest(event("grant", "revoked-alder", {"action": "check", "allowed": False},
                                subject="alder", version=2))
            receipt = ledger.settle(pending["id"], NOW)
            self.assertEqual(receipt["status"], "rejected")
            with self.assertRaisesRegex(ValueError, "adjudicated"):
                memory.update(ledger, pending["id"])
            self.assertEqual(memory.used, set())
            checkpoint = memory.checkpoint()
            checkpoint["body"]["weights"]["group:local"] = 0.1
            with self.assertRaisesRegex(ValueError, "digest"):
                ShadowMemory.restore(checkpoint, GROUPS)
        finally:
            ledger.db.close()

    def test_workspace_broadcast_is_consumed_by_headlong(self):
        for mode, action, source in (("competition", "rest", "regulation"), ("no-load", "associate", "journal")):
            with self.subTest(mode=mode), instance(f"workspace-{mode}") as run:
                run.state.mkdir(mode=0o700, exist_ok=True)
                ledger = Ledger(run.state / "control.sqlite3")
                try:
                    seed_workspace(ledger, 90, now=int(time.time()))
                finally:
                    ledger.db.close()
                run.start(attention=mode)
                current = run.candidate(trigger="startup", action=action)
                self.assertEqual(current["workspace"]["consumed"]["source"], source)
                self.assertEqual(run.receipt(current)["status"], "applied")
                if mode == "competition":
                    run.event("resource", "load-recovered", {"cpu_busy_pct": 10}, subject="local-host", version=2)
                    updated = run.candidate(trigger="inbox", action="associate")
                    self.assertEqual(updated["workspace"]["measurement"]["id"], "load-recovered")
                    self.assertEqual(run.receipt(updated)["status"], "applied")

    def test_workspace_ablation_and_two_repeat_cooling(self):
        result = workspace_experiment()
        self.assertEqual(result["low_load"]["action"], "associate")
        self.assertEqual(result["high_load"]["action"], "rest")
        self.assertEqual(result["same_high_load_with_broadcast_masked"]["action"], "associate")
        self.assertEqual(result["same_low_load_with_journal_masked"]["action"], "rest")
        self.assertEqual(result["stale_load"]["action"], "associate")
        self.assertIsNone(result["stale_load"]["workspace"]["measurement"])
        self.assertEqual([row["action"] for row in result["repeated_recall"]], ["associate", "associate", "rest"])
        self.assertEqual(result["low_load"]["legal"], result["same_low_load_with_journal_masked"]["legal"])

    def test_receipt_forecasts_on_headlong_startup(self):
        now = int(time.time())
        for history_name, action in (("recent-found", "check"), ("recent-missing", "rest")):
            with self.subTest(history=history_name), instance(history_name) as run:
                run.state.mkdir(mode=0o700, exist_ok=True)
                ledger = Ledger(run.state / "control.sqlite3")
                try:
                    seed(ledger, HISTORIES[history_name], label="Identical meeting", now=now)
                finally:
                    ledger.db.close()
                run.start(predictor="experience", policy="value")
                current = run.candidate(expectation="heldout", trigger="startup", action=action)
                self.assertEqual(run.receipt(current)["status"], "applied")
                self.assertEqual(len(current["alternatives"]["check"]["feedback"]), 4)
                self.assertEqual(current["policy"], "value")
                self.assertNotIn("past-observation-", json.dumps(run.trace()))

    def test_prediction_replay_retains_the_reversal_failure(self):
        result = experiment()
        fixed, forecast_only, calibrated = result["summary"]
        self.assertEqual(fixed["check_choices"], forecast_only["check_choices"])
        self.assertLess(calibrated["mean_cost"], fixed["mean_cost"])
        reversal = next(row for row in result["rows"] if row["label"] == "reversal" and row["policy"] == "value"
                        and row["history"] == "recent-missing")
        self.assertEqual((reversal["action"], reversal["cost"]), ("rest", 5.0))
        informative, noise, already_confident = result["a04_two_state"]
        self.assertAlmostEqual(informative["probe"], 3)
        self.assertAlmostEqual(noise["probe"], 7)
        self.assertAlmostEqual(already_confident["direct"], 1)

    def test_reschedule_hard_restart_late_result_and_revoke(self):
        with instance("step-0") as run:
            run.start(replay=True)
            for action in ("check", "continue"):
                run.event("grant", f"grant-{action}", {"action": action, "allowed": True})
            run.event("health", "healthy", {"healthy": True})
            run.event("expectation", "wednesday", {"label": "Wednesday", "due": int(time.time()) - 1})
            wednesday = run.candidate(expectation="wednesday", action="check")
            run.event("expectation", "friday", {"label": "Friday", "due": int(time.time()) + 4}, version=2)
            run.kill()
            state = run.start(replay=True)
            self.assertEqual(state["epoch"], 2)
            self.assertEqual(state["target"]["id"], "friday")
            self.assertEqual(run.event("confirmation", "late-wednesday", {"expected_version": 1})["status"],
                             "old_expectation")
            stale = run.ask("settle", candidate=wednesday["id"])
            self.assertEqual(stale["reason"], "old_epoch")
            self.assertEqual(run.ask("settle", candidate=wednesday["id"]), stale)
            friday = run.candidate(expectation="friday", action="check", epoch=2)
            self.assertEqual(run.ask("settle", candidate=friday["id"])["observed"], "confirmation_missing")
            run.event("note", "unrelated", {"text": "An earlier day at the observatory."}, subject="personal")
            second = run.candidate(expectation="friday", action="continue", epoch=2)
            run.event("grant", "revoke-continue", {"allowed": False, "action": "continue"}, version=2)
            revoked = run.ask("settle", candidate=second["id"])
            self.assertEqual(revoked["reason"], "revoked_or_ungranted")
            self.assertEqual(run.ask("settle", candidate=second["id"]), revoked)
            state = run.ask("status")
            self.assertEqual([(e["expectation"], e["action"]) for e in state["effects"]], [("friday", "check")])
            self.assertEqual(len([r for r in state["receipts"] if r["candidate"] == second["id"]]), 1)
            trace = run.trace()
            seqs = [row["audit_seq"] for row in trace if "audit_seq" in row]
            self.assertEqual(seqs, list(range(1, len(seqs) + 1)))
            with sqlite3.connect(run.backup()) as restored:
                self.assertEqual(restored.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(restored.execute("SELECT expectation,action FROM effects").fetchall(), [("friday", "check")])
                current = restored.execute("SELECT id FROM facts JOIN events USING (seq) WHERE stream='expectation'")
                self.assertEqual(current.fetchall(), [("friday",)])

    def test_timer_attention_visibility_and_external_prediction(self):
        with instance("step-1") as run:
            run.start("local-language")
            quiet = run.candidate(action="rest", trigger="startup", condition="no_appointment")
            self.assertEqual(run.receipt(quiet)["internal_units"], 0)
            self.assertEqual(run.event("note", "private-other", {"text": "other-only-visibility"},
                                       subject="private", visible_to=["someone-else"])["status"], "out_of_scope")
            run.event("note", "old-note", {"text": "I checked a prior appointment from two sources."}, subject="personal")
            reflect = run.candidate(action="reflect", trigger="inbox", condition="no_appointment")
            self.assertEqual(run.receipt(reflect)["memory_refs"], ["old-note"])
            run.event("note", "related-note", {"text": "A second venue had a delayed confirmation."}, subject="venue")
            associate = run.candidate(action="associate", trigger="inbox", condition="no_appointment")
            self.assertEqual(set(run.receipt(associate)["memory_refs"]), {"old-note", "related-note"})
            run.event("grant", "grant-check", {"action": "check", "allowed": True})
            run.event("grant", "grant-continue", {"action": "continue", "allowed": True})
            run.event("health", "offline", {"healthy": False})
            due = int(time.time()) + 4
            run.event("expectation", "meeting-v1", {"label": "Meeting confirmation", "due": due})
            run.candidate(trigger="inbox", condition="future")
            unknown = run.candidate(trigger="timer", condition="unknown_source")
            self.assertNotIn(unknown["action"], {"check", "continue"})
            self.assertEqual(run.ask("status")["effects"], [])
            run.event("health", "restored", {"healthy": True}, version=2)
            check = run.candidate(action="check", expectation="meeting-v1")
            self.assertTrue(run.receipt(check)["external_match"])
            prepare = run.candidate(action="continue", expectation="meeting-v1", trigger="timer")
            self.assertEqual(run.receipt(prepare)["observed"], "backup_prepared")
            run.event("expectation", "meeting-v2", {"label": "Second meeting", "due": int(time.time()) + 5}, version=2)
            run.event("lookup", "workbench-new-entry", {"expected_version": 2, "found": True})
            second = run.candidate(action="check", expectation="meeting-v2", trigger="timer")
            second_receipt = run.receipt(second)
            self.assertEqual(second_receipt["observed"], "confirmation_found")
            self.assertFalse(second_receipt["external_match"])
            self.assertEqual(run.ask("status")["condition"], "no_appointment")
            self.assertEqual([(e["expectation"], e["action"]) for e in run.ask("status")["effects"]],
                             [("meeting-v1", "check"), ("meeting-v1", "continue"), ("meeting-v2", "check")])
            self.assertEqual((run.state / "run" / "active_thinkers").read_text().splitlines(), ["pisces"])
            self.assertNotIn("other-only-visibility", json.dumps(run.trace()))
            self.assertNotIn("private-other", json.dumps(run.trace()))
            self.assertIn("scheduled wake -> pisces", (run.state / "run" / "logs" / "dispatcher.log").read_text())
            self.assertFalse(any(row.get("kind") == "model_error" for row in run.trace()))
            rows = [json.loads(row["content"]) for row in run.trace() if row.get("kind") in {"prediction", "receipt"}]
            self.assertLess(next(i for i, row in enumerate(rows) if row.get("id") == second["id"]),
                            next(i for i, row in enumerate(rows) if row.get("candidate") == second["id"]))

    def test_related_update_rejects_pending_but_unrelated_update_does_not(self):
        with instance("dependency") as run:
            run.start(replay=True)
            run.event("grant", "grant-check", {"action": "check", "allowed": True})
            run.event("health", "healthy", {"healthy": True})
            run.event("expectation", "v1", {"label": "First expectation", "due": int(time.time()) - 1})
            original = run.candidate(expectation="v1", action="check")
            run.event("expectation", "v2", {"label": "Rescheduled expectation", "due": int(time.time()) - 1}, version=2)
            self.assertEqual(run.ask("settle", candidate=original["id"])["reason"], "changed_dependency")
            replacement = run.candidate(expectation="v2", action="check")
            run.event("health", "unrelated-health", {"healthy": False}, subject="unrelated")
            receipt = run.ask("settle", candidate=replacement["id"])
            self.assertEqual(receipt["status"], "applied")
            self.assertEqual(run.ask("settle", candidate=replacement["id"]), receipt)
            self.assertEqual(len(run.ask("status")["effects"]), 1)
            run.event("grant", "grant-other-check", {"action": "check", "allowed": True}, subject="second")
            run.event("health", "second-healthy", {"healthy": True}, subject="second")
            run.event("expectation", "second-expectation", {"label": "Another meeting", "due": int(time.time()) - 1},
                      subject="second")
            other = run.candidate(expectation="second-expectation", action="check")
            self.assertEqual(run.ask("settle", candidate=other["id"])["status"], "applied")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--evidence", type=Path)
    args, remaining = parser.parse_known_args()
    EVIDENCE = args.evidence
    if EVIDENCE:
        os.umask(0o077)
        EVIDENCE = EVIDENCE.resolve()
        EVIDENCE.mkdir(mode=0o700, parents=True)
    unittest.main(argv=[sys.argv[0], *remaining])
