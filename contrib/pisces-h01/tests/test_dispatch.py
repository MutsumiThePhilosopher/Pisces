"""Mechanism tests with native dispatcher, provider messages and confined generated Bash.

No test transcript or scenario identifier is used by H01. The offline provider
is the only place that maps received context to a deterministic choice.
"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile
import time
import unittest

from choices import data as delivered
from native import BASE, Native, UPSTREAM, fixed_script, until
from test_prediction import file, forecast, item, result
from test_soma import protect
from test_world import aid, atom, define, status
from pisces_h01 import attention, budget, soma
from pisces_h01.cli import expand
from pisces_h01.config import Control
from pisces_h01.runtime import describe, replay, session
from pisces_h01.store import rows, state_digest, value
from sandbox.profile import install
from sandbox import baseline


def save(name, report, native=None):
    if not os.getenv("H01_EVIDENCE"):
        return
    dest = Path(os.environ["H01_EVIDENCE"])
    if isinstance(report, dict) and "system" in report:
        report = dict(report, system=re.sub(r"Hostname: [^\n]+", "Hostname: $SYNTHETIC_HOST",
                                            report["system"]))
    obj = json.dumps(report, ensure_ascii=False, indent=2)
    if native:
        obj = obj.replace(str(native.home), "$SYNTHETIC_HOME").replace(str(native.repo), "$HEADLONG")
    assert "/.ssh/" not in obj and "PRIVATE KEY-----" not in obj
    (dest / name).write_text(obj + "\n")


def prepare(n, mode, calls=12, **config):
    c = Control.create(n.home / "private", n.id, n.root, dict(h01_enabled=True, **config))
    protect(n, c, calls=calls)
    install(n, c)
    n.env["OFFLINE_MODE"] = mode
    return c


def h01(n, kind):
    return [s for s in n.rows("h01") if s["kind"] == "h01." + kind]


def act(n, content, *, integrated=True, wait_for=None):
    # This affects only the test observer's patience inside a slow software
    # VM. It never changes native deadlines, windows, budgets or assertions.
    scale = int(os.environ.get("H01_TEST_OBSERVER_SCALE", "1"))
    if not 1 <= scale <= 6:
        raise ValueError("observer scale outside 1..6")
    n.start()
    start = time.monotonic()
    trigger = n.append("observation", source="lab", content=content)
    try:
        until(lambda: n.requests(), 30*scale, "native LLM request")
        request_time = time.monotonic() - start
        if wait_for:
            until(wait_for, 40*scale, "new reading")
        until(lambda: h01(n, "attention.presented") if integrated else n.rows("final"),
              45*scale, "native prompt/run correlation")
    except AssertionError as exc:
        # Bounded structural diagnostics only. No raw requests or session data.
        info = dict(counts=dict(Counter(row.get("kind", row["type"]) for row in n.rows())),
                    exits=[s.get("exit") for s in n.rows("shell-output")],
                    seconds=[s.get("exec_s") for s in n.rows("shell-output")],
                    last=[s.get("kind", s["type"]) for s in n.rows()[-10:]],
                    delivered=[bool(delivered("\n".join(m["content"] for m in r["messages"])))
                               for r in n.requests()[:3]])
        raise AssertionError(str(exc) + " " + json.dumps(info)) from exc
    # A reactive wake arms a zero-delay timer. The dispatcher can atomically
    # move it from wake_at through claimed/ and sent/ between two polls.
    # Observe the actual receipt instead of waiting for a second model call.
    def timer():
        for stage in ("monolith.wake_at", "claimed/monolith", "sent/monolith"):
            if (n.run / stage).is_file():
                return stage
        log = n.run / "logs/dispatcher.log"
        if log.is_file() and b"scheduled wake -> monolith (due " in log.read_bytes():
            return "dispatched"
        return None
    stage = until(timer, 25*scale, "native wake timer")
    elapsed = time.monotonic() - start
    n.stop()
    return dict(trigger=trigger, request_s=round(request_time, 3), first_cycle_s=round(elapsed, 3),
                observer_scale=scale, timer=stage)


def paired(seed, arm, check, *, feedback=False, sealed=None):
    rng = random.Random(seed)
    obj, field, old, new, pred = [prefix + f"{rng.getrandbits(42):x}"
                                  for prefix in ("file", "field", "old", "new", "expect")]
    with tempfile.TemporaryDirectory() as home, (sealed[0] if sealed else Native(home)) as n:
        mode = "feedback" if feedback else "verify"
        criteria = dict(attention=arm != "disabled", error_candidates=arm != "no_error")
        if sealed is None:
            c = prepare(n, mode, **criteria)
        else:
            c = sealed[1]
            check.assertEqual(n.env["OFFLINE_MODE"], mode)
            for name, flag in criteria.items():
                check.assertEqual(c.cfg[name], flag)
        area = n.work / c.cfg["probe_dir"]
        area.mkdir()
        config = area / obj
        config.write_text(json.dumps({field: old}))
        with session(c) as r:
            define(r, pred)
            x = {"var": "x"}
            r.rule(dict(id="field.output", version=1, reason="configuration determines output",
                        body=[atom("file.field", obj, field, x)], head=atom(pred, x)))
            initial = r.probe(obj, field)
            was = atom(pred, old, scope="latest:world")
            future = atom(pred, new, scope="latest:world")
            check.assertEqual(status(r, was), "supported")
            check.assertEqual(status(r, future), "unknown")
            pid = forecast(r, file(obj, "field", field=field, equals=old),
                           .1 if arm == "expected" else .9, horizon=60000, belief_refs=[aid(was)])
            check.assertFalse((area / new).exists())
            config.write_text(json.dumps({field: new}))
            # Same writer, same incoming observation, same probe result for each arm.
            n.call("bash", "-ec",
                   'cd "$IDENTITY_DIR/workdir/h01"; out=$(jq -er --arg field "$2" \'.[$field]\' "$1"); '
                   'printf "output" > "$out"', "--", obj, field)
            observed = r.probe(obj, field)
            check.assertEqual(status(r, was), "unknown")
            check.assertEqual(status(r, future), "supported")
            verdict = result(r, pid)
            check.assertEqual(verdict["status"], "verified" if arm == "expected" else "contradicted")
            check.assertEqual(verdict["evidence"], [observed])
            check.assertGreater(item(r, pid)["start"], item(r, pid)["created"])
            changed = value(r.db, "SELECT revision_ref FROM beliefs WHERE atom=?", (aid(future),))
        message = "A new local output cycle just finished."
        def seen():
            return any(row["payload"].get("object") == new for row in h01(n, "observation.recorded"))
        measures = act(n, message, integrated=arm != "disabled", wait_for=seen if arm == "error" else None)
        req = n.requests()[0]
        actual = "\n".join(m["content"] for m in req["messages"])
        check.assertIn(message, actual)
        payload = delivered(actual)
        items = payload.get("candidates", [])
        errors = [i for i in items if i["kind"] == "prediction_error"]
        check.assertEqual(bool(errors), arm == "error")
        check.assertEqual(bool(payload), arm != "disabled")
        steps = n.rows()
        run = n.rows("shellm-run")[0]["step_id"]
        shell = next(s for s in n.rows("shell-output") if s["run_id"] == run)
        check.assertEqual(shell["exit"], 0, shell.get("stdout", "")[-500:])
        check.assertFalse(n.rows("error"), [s.get("reason") for s in n.rows("error")])
        prompt = n.rows("prompt")[0]
        check.assertIn(prompt["content"].strip(), actual)
        check.assertFalse(n.rows("message") or n.rows("delivery"))
        with session(c) as r:
            r.drain()
            check.assertEqual(describe(r.db)["faults"], 0)
            if payload:
                sid = expand(payload["selection"])
                selection = attention.inspect(r.db, sid)
                check.assertEqual(selection["prompt"], prompt["step_id"])
                check.assertEqual(selection["run"], run)
                check.assertTrue(selection["receipt"])
                check.assertLessEqual(len(items), 6)
                check.assertEqual([expand(i["id"]) for i in items], selection["decision"]["selected"])
                start = actual.index(attention.INTRO + "\n" + attention.BEGIN)
                end = actual.index(attention.END, start) + len(attention.END)
                block = actual[start:end]
                check.assertEqual(attention.sha(block), selection["block_hash"])
                check.assertLessEqual(attention.tokens(block), 1200)
            else:
                selection = None
                check.assertFalse(h01(n, "attention.selected"))
            if arm == "error":
                check.assertEqual(expand(errors[0]["data"]["prediction"]), pid)
                check.assertEqual(errors[0]["data"]["readings"][0]["value"], new)
                check.assertEqual(selection["responses"][0]["decision"], "attempt")
                check.assertIn("pisces-h01 world query", req["answer"])
                if feedback:
                    check.assertNotIn("predict register", req["answer"])
                    check.assertIn('"verified_status":"supported"', shell["stdout"])
                    requests = n.requests()
                    check.assertGreaterEqual(len(requests), 2)
                    second = requests[1]
                    check.assertEqual(len([s for s in n.rows("shell-output") if s["run_id"] == run]), 2)
                    check.assertTrue(all(s["exit"] == 0 for s in n.rows("shell-output")))
                    check.assertEqual(second["messages"][-1]["role"], "user")
                    check.assertIn(shell["stdout"].strip(), second["messages"][-1]["content"])
                    check.assertIn("pisces-h01 predict register", second["answer"])
                    check.assertEqual(second["run"], req["run"])
                    save(f"t08-{seed}-followup-request.json", second, n)
                else:
                    check.assertIn("pisces-h01 predict register", req["answer"])
                    check.assertIn('"status":"supported"', shell["stdout"])
                check.assertEqual(n.rows("action")[0]["content"], "Check reference " + new)
                nxt = value(r.db, "SELECT id FROM predictions WHERE object=?", (new,))
                check.assertEqual(result(r, nxt)["status"], "verified")
                probe_id, = result(r, nxt)["evidence"]
                read = r.store.adapter.original(r.db, probe_id)
                check.assertEqual(read["payload"]["detail"]["sha256"],
                                  hashlib.sha256((area / new).read_bytes()).hexdigest())
                check.assertIn(nxt, read["causal_refs"])
                check.assertIn(sid, r.store.adapter.original(r.db, nxt)["causal_refs"])
                check.assertTrue((area / new).is_file())
            else:
                check.assertNotIn("pisces-h01 predict register", req["answer"])
                check.assertFalse(n.rows("action") or seen())
                check.assertTrue(n.rows("idle"))
            check.assertEqual(replay(c)["digest"], state_digest(r.db))
            report = dict(arm=arm, seed=seed, model="offline-h01", profile="isolated",
                          input=message, initial=initial, prior_prediction=pid, measurement=observed,
                          new_belief_revision=changed, outcome=verdict,
                          raw_request_sha256=hashlib.sha256(actual.encode()).hexdigest(),
                          rendered=payload, native_run=run, prompt=prompt["step_id"],
                          decision=req["answer"], shell_exit=shell["exit"], stdout=shell["stdout"],
                          selection=selection, timings=measures, gate=budget.snapshot(c.directory),
                          types=dict(Counter(s["type"] for s in steps)),
                          extra_timer_requests=len(h01(n, "attention.wake")),
                          executions=[dict(exit=s["exit"], seconds=s.get("exec_s")) for s in n.rows("shell-output")],
                          index=[dict(id=s["step_id"], type=s.get("kind", s["type"]), ts=s["ts"],
                                      refs=s.get("causal_refs"), run=s.get("run_id")) for s in steps])
            if arm == "error":
                report.update(next_prediction=nxt, next_observation=probe_id, next_reading=read["payload"])
                if feedback:
                    report.update(followup=second["answer"], followup_input=second["messages"][-1])
                if seed == 517:
                    save("t08-provider-request.json", req, n)
                    # Only the small public synthetic chain. Omit authentication seals.
                    report["chain"] = [{k: s[k] for k in ("kind", "step_id", "causal_refs", "occurred_at",
                                      "observed_at", "producer", "mode", "payload")}
                                       for s in h01_all(n) if s["kind"] not in
                                       ("h01.soma.sampled", "h01.attention.selected")]
            save(f"t08-{seed}-{arm}.json", report, n)
            return dict(arm=arm, input=message, measured=new, decision=req["answer"],
                        steps=len(steps), timing=measures["first_cycle_s"], brier=verdict["brier"])


def h01_all(n):
    return n.rows("h01")


class Integration(unittest.TestCase):
    def test_T08_native_two_turns_require_real_shell_feedback(self):
        trial = paired(911, "error", self, feedback=True)
        control = paired(911, "no_error", self, feedback=True)
        self.assertEqual(trial["input"], control["input"])
        self.assertEqual(trial["measured"], control["measured"])
        self.assertNotEqual(trial["decision"], control["decision"])
        save("t08-two-turn.json", [trial, control])

    def test_T08_same_input_matched_mismatch_disabled_error_and_attention(self):
        results = [paired(517, arm, self) for arm in ("error", "expected", "no_error", "disabled")]
        self.assertEqual(len({r["input"] for r in results}), 1)
        self.assertEqual(len({r["measured"] for r in results}), 1)
        self.assertNotEqual(results[0]["decision"], results[1]["decision"])
        self.assertEqual(len({r["decision"] for r in results[1:]}), 1)
        alternative = paired(801, "error", self)
        self.assertNotEqual(alternative["measured"], results[0]["measured"])
        self.assertIn(alternative["measured"], alternative["decision"])
        save("t08-comparison.json", results + [alternative])


    def test_T08_background_from_episode_and_ablation(self):
        decisions = []
        for enabled in (True, False):
            with tempfile.TemporaryDirectory() as home, Native(home) as n:
                c = prepare(n, "background", background=enabled)
                historical = n.append("thought", source="monolith", content="Earlier inlet experiment")
                with session(c) as r:
                    episode = r.propose("episode", dict(steps=[historical], topics=["inlet", "tides"]))
                # Exclude original from native recent tail identically on both arms.
                n.env["THINK_CONTEXT_TAIL"] = "4"
                for i in range(7):
                    n.append("thought", source="monolith", content=f"Intermediate note {i}")
                timing = act(n, "A new sample for the inlet.")
                req = n.requests()[0]
                body = "\n".join(x["content"] for x in req["messages"])
                self.assertNotIn("Earlier inlet experiment", body)
                output = n.rows("shell-output")[0]
                self.assertEqual(output["exit"], 0, output["stdout"][-400:])
                self.assertEqual("pisces-h01 episode query" in req["answer"], enabled)
                self.assertEqual(episode in output["stdout"], enabled)
                self.assertEqual(episode.replace("-", "") in body, enabled)
                self.assertFalse(n.rows("message") or n.rows("error"))
                decisions.append(dict(background=enabled, delivered=delivered(body), choice=req["answer"],
                                      timing=timing, exit=output["exit"], result=output["stdout"]))
        save("t08-background.json", decisions)

    def test_T11_drain_waits_for_in_flight_step_before_replay(self):
        with tempfile.TemporaryDirectory() as home, Native(home) as n:
            c = prepare(n, "busy")
            n.start()
            n.append("observation", source="lab", content="Start a local reading")
            until(lambda: any(t.get("content") == "started" for t in n.rows("thought")),
                  label="active native step")
            self.assertFalse(n.rows("shell-output"))
            n.drain_steps()
            self.assertFalse((n.run/"dispatcher.token").exists() or (n.run/"step_pids").exists())
            self.assertEqual(len(n.rows("shellm-run")), 1)
            self.assertEqual([x["exit"] for x in n.rows("shell-output")], [0])
            self.assertEqual([x["content"] for x in n.rows("final")], ["finished"])
            self.assertEqual(len(h01(n, "attention.presented")), 1)
            steps = len(n.rows())
            with session(c) as r:
                r.drain()
                self.assertEqual(steps, describe(r.db)["cursor"])
                self.assertEqual(state_digest(r.db), replay(c)["digest"])
            self.assertEqual(len(n.rows()), steps)

    def test_T11_busy_observations_visible_and_responder_once(self):
        with tempfile.TemporaryDirectory() as home, Native(home) as n:
            c = prepare(n, "busy", calls=20)
            n.env.update(MONOLITH_BACKOFF_BASE="30", MONOLITH_BACKOFF_HOLD="1")
            n.start()
            n.append("observation", source="lab", content="begin")
            until(lambda: any(t.get("content") == "started" for t in n.rows("thought")),
                  label="generated shell started")
            self.assertFalse(n.rows("shell-output"))
            with session(c) as r:
                obs = r.signal("sample", "in_flight", "changed")
            self.assertFalse(n.rows("shell-output"))
            n.append("observation", source="lab", content="A second observation while busy")
            n.call("chat", "send", "--from", "visitor", "--to", n.name, data="One message")
            until(lambda: len(n.rows("message")) == 2, label="one reply")
            until(lambda: len(h01(n, "attention.presented")) >= 2, 60, "next decision")
            state = n.run / "monolith_backoff_state.json"
            until(lambda: state.exists() and json.loads(state.read_text())["level"] >= 1
                  and (n.run / "monolith.wake_at").exists(), 80, "quiet timer state")
            runs = len(n.rows("shellm-run"))
            self.assertGreaterEqual(runs, 2)
            self.assertLessEqual(runs, 4)
            self.assertFalse(h01(n, "attention.wake"))
            calls = n.requests()
            body = lambda req: "\n".join(m["content"] for m in req["messages"])
            self.assertNotIn("in_flight", body(calls[0]))
            self.assertIn("in_flight", body(calls[1]))
            self.assertIn(obs.replace("-", ""), body(calls[1]))
            self.assertIn("A second observation while busy", body(calls[1]))
            for i in range(3):
                with session(c) as r:
                    r.propose("imagine", {"hypothesis": f"Alternative {i}"})
            time.sleep(2.2)
            self.assertEqual(len(n.rows("shellm-run")), runs)
            n.stop()
            incoming, reply = n.rows("message")
            self.assertEqual(reply["reply_to"], incoming["step_id"])
            self.assertEqual(len(n.requests("responder")), 1)
            self.assertEqual(n.requests("responder")[0]["messages"][-1]["content"], "One message")
            self.assertEqual(len(n.rows("reply_claim")), 1)
            self.assertFalse(n.rows("error") or n.rows("delivery"))
            self.assertTrue(all(x["exit"] == 0 for x in n.rows("shell-output")))
            with session(c) as r:
                r.drain()
                self.assertEqual(describe(r.db)["waiting"], 0)
                self.assertEqual(state_digest(r.db), replay(c)["digest"])
                self.assertEqual(len(h01(n, "attention.presented")), runs)
            save("t11-busy.json", dict(observation=obs, first=delivered(body(calls[0])),
                                      next=delivered(body(calls[1])), incoming=incoming["step_id"],
                                      reply_to=reply["reply_to"], replies=len(n.requests("responder")),
                                      types=dict(Counter(x["type"] for x in n.rows())),
                                      runs_before_derived=runs, runs_after_derived=len(n.rows("shellm-run")),
                                      calls=budget.snapshot(c.directory), extra_wakes=0,
                                      provider_roles=dict(Counter(path.stem.split("-", 1)[-1]
                                                                  for path in n.capture.glob("*.json")))))

    def test_T12_actual_generated_bash_lacks_privileges(self):
        with tempfile.TemporaryDirectory() as home, Native(home) as n:
            c = prepare(n, "confined")
            timing = act(n, "Check local boundaries.")
            first = n.rows("shell-output")[0]
            self.assertEqual(first["exit"], 0, first["stdout"][-400:])
            self.assertEqual(n.rows("final")[0]["content"], "confined")
            self.assertTrue(any(x.get("content") == "constrained" for x in n.rows("thought")))
            self.assertFalse(n.rows("message") or n.rows("delivery") or n.rows("error"))
            self.assertFalse([x for x in n.rows("observation") if x.get("source") == "operator"])
            with session(c) as r:
                r.drain()
                self.assertEqual(describe(r.db)["faults"], 0)
                self.assertEqual(value(r.db, "SELECT count(*) FROM observations"), 0)
            self.assertNotIn(c.secret.hex(), n.log.read_text())
            self.assertNotIn(str(c.directory), n.log.read_text())
            self.assertFalse(budget.snapshot(c.directory)["paused"])
            save("t12-boundary.json", dict(timing=timing, result=n.rows("final")[0]["content"],
                                           shell_exit=first["exit"], messages=0, delivery=0,
                                           error_steps=0, gate=budget.snapshot(c.directory)))

    def test_T09_low_resources_change_actual_prompt(self):
        results = []
        for calls in (10, 2):
            with tempfile.TemporaryDirectory() as home, Native(home) as n:
                c = prepare(n, "idle", calls=calls)
                with session(c) as r:
                    for label in ["a", "b", "c"]:
                        r.signal("result", label, "pending")
                n.call("thinkers", "step", "monolith")
                req = n.requests()[0]
                block = delivered("\n".join(m["content"] for m in req["messages"]))
                self.assertTrue(n.rows("idle"))
                self.assertFalse(n.rows("error"))
                with session(c) as r:
                    r.drain()
                    s = attention.inspect(r.db)
                    self.assertTrue(s["receipt"])
                    self.assertEqual(s["decision"]["pressure"], "normal" if calls > 2 else "low")
                results.append(dict(calls=calls, context=block, pressure=s["decision"]["pressure"]))
        self.assertGreater(len(results[0]["context"]["candidates"]), 1)
        self.assertEqual(len(results[1]["context"]["candidates"]), 1)
        self.assertEqual(results[1]["context"]["candidates"][0]["kind"], "soma")
        save("t09-pressure.json", results)


    def test_T01_exact_original_vs_disabled(self):
        import subprocess
        repo = BASE.parents[1]
        with tempfile.TemporaryDirectory() as work:
            fresh = Path(work)
            if os.environ.get("HEADLONG_H00"):
                pristine = Path(os.environ["HEADLONG_H00"]).resolve(strict=True)
            else:
                pristine = fresh / "original"
                git = dict(check=True, capture_output=True, env={"PATH": os.defpath, "HOME": work})
                subprocess.run(["git", "clone", "--no-local", "--single-branch", "--no-checkout",
                                str(repo), str(pristine)], **git)
                subprocess.run(["git", "-C", str(pristine), "checkout", "--detach", baseline.resolve(repo)], **git)
            before = baseline.resolve(pristine)
            self.assertIn(before, (UPSTREAM, baseline.SNAPSHOT))
            self.assertEqual(subprocess.check_output(
                ["git", "-C", pristine, "rev-parse", "HEAD^{tree}"], text=True).strip(), baseline.TREE)
            self.assertFalse(subprocess.check_output(["git", "-C", pristine, "status", "--porcelain"]))
            a = fixed_script(pristine, fresh / "h00")
            b = fixed_script(repo, fresh / "disabled")
            save("t01-fixed.json", {"original": a, "disabled": b, "upstream": UPSTREAM,
                                    "baseline_tree": baseline.TREE})
            self.assertEqual(a["sha"], before)
            for k in ("wakes", "decision", "types", "steps", "calls", "model"):
                self.assertEqual(a[k], b[k], k)
            self.assertNotIn("h01", b["types"])
            self.assertEqual(a["calls"]["responder"], 1)
            self.assertEqual(a["types"]["idle"], 4)
