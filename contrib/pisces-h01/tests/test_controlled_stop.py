"""Keep accepted work on measured refusals. Exercise a real foreground slot and sealed reader."""
from pathlib import Path
import runpy
import subprocess
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from native import BASE
from pisces_h01 import native_model
from pisces_h01.codec import Fault, Rejected
from sandbox import focus, interval, night_review, vault, wake


class ControlledStop(TestCase):
    def test_T02_T09_T11_no_execution_refund_or_retry_on_output_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            slot = str(Path(tmp)/"trial")
            subprocess.run([BASE/"deploy/pisces-night", "--offline", slot, "--once"],
                           input=b"An empty workshop.", capture_output=True, check=True, timeout=120)
            run = runpy.run_path(str(BASE/"deploy/pisces-wake"))["wake"]
            trial = runpy.run_path(str(BASE/"deploy/chatgpt-session"))
            turn = trial["turn"]
            n = []
            measured = dict(in_tok=550, out_tok=2933, think_tok=2588)
            def code(path):
                return trial if Path(path).name == "chatgpt-session" else runpy.run_path(str(path))
            def refusal(auth, options, prompt):
                self.assertIsNone(auth)
                self.assertEqual(options["requested_effort"], "max")
                n.append(1)
                if len(n) == 1:
                    return turn(auth, options, prompt)
                options["receipt"] = dict(category="output_limit", phase="decode",
                                          measured=measured, client_retries=0)
                raise Fault("provider_output_limit")
            with vault.locked(slot, native_model.SIMULATED) as (base, info):
                period = focus.Period(slot, base, info, real=False)
                with patch.dict(run.__globals__, runpy=SimpleNamespace(run_path=code)), \
                     patch.dict(trial["launch"].__globals__, turn=refusal):
                    status = period.run(run)
                self.assertEqual(status["closed"]["reason"], "incomplete")
                self.assertFalse(status["pending"] or status["active"] or status["sent_external"])
                self.assertFalse(status["last"]["complete"])
                self.assertEqual(status["reserved"], 2)
                self.assertEqual(len(n), 2)
                self.assertEqual(status["totals"]["unmetered"], 1)  # one absent native usage row
                self.assertEqual(status["totals"]["out_tok"], 7)  # only the accepted response
                self.assertEqual(status["last"]["activities"]["shell-output"], 1)
                self.assertEqual(status["last"]["activities"]["final"], 0)
                boundary = status["last"]["boundary"]
                self.assertEqual(boundary["reason"], "provider_output_limit")
                self.assertEqual(boundary["refused_usage"], measured)
                self.assertIn("2933", focus.brief(focus.status(slot, detailed=True)))
                self.assertEqual(interval.read(base, "follow-02.json")["boundary"], boundary)
                self.assertTrue(night_review.review(slot, True)["verified"])
                self.assertEqual(vault.generation(base/"checkpoints"), 2)
                with self.assertRaises(Rejected):
                    focus.verify_boundary(status["last"], {})
                with self.assertRaises(Rejected):
                    wake.check_boundary(boundary, True, 0)

    def test_T09_T11_controller_alarm_distinct_from_network(self):
        for category in ("worker_timeout", "network", "output_limit"):
            result = dict(interrupted=["hash"], complete=False)
            report = dict(result=result, requests=[dict(unavailable=category, rtt_s=63.15,
                max_output=2048, requested_effort="max")])
            detail = wake.boundary(report)
            self.assertEqual(detail["reason"], "provider_" + category)
            self.assertEqual(detail["elapsed_ms"], 63150)
            self.assertNotIn("refused_usage", detail)
            with self.assertRaises(Rejected):
                wake.check_boundary(dict(detail, reason="voluntary_final"), False, 1)
            with self.assertRaises(Rejected):
                wake.check_boundary(dict(detail, refused_usage={"text":"untrusted"}), False, 1)
            with self.assertRaises(Rejected):
                wake.check_boundary(dict(detail, refused_usage={"out_tok":22,"think_tok":23}), False, 1)
        with self.assertRaises(Rejected):
            wake.ending(dict(result=result, requests=[dict(unavailable="arbitrary")]))

    def test_T08_T09_T11_T12_private_window_only_large_limit_through_real_adapter(self):
        from pisces_h01 import limits
        from pisces_h01 import codex_rpc as rpc
        selected = limits.Limits(shared_max_output=4096, shared_timeout=85)
        with tempfile.TemporaryDirectory() as tmp:
            slot = str(Path(tmp)/"window")
            subprocess.run([BASE/"deploy/pisces-night", "--offline", slot, "--once"],
                           input=b"Paper and light.", capture_output=True, check=True, timeout=120)
            run = runpy.run_path(str(BASE/"deploy/pisces-wake"))["wake"]
            trial = runpy.run_path(str(BASE/"deploy/chatgpt-session"))
            turn = trial["turn"]
            calls = []
            def code(path):
                return trial if Path(path).name == "chatgpt-session" else runpy.run_path(str(path))
            def capture(auth, options, prompt):
                self.assertIsNone(auth)
                self.assertTrue(options["shared"] and limits.private_shell(prompt["system"]))
                self.assertEqual(options["requested_effort"], "max")
                self.assertEqual(options["worker_seconds"], 85)
                self.assertEqual(prompt["max_output"], 4096)
                wire, _ = rpc.render(prompt, rpc.wake_instructions(options["wake_turns"], shared=True),
                                     shared=True)
                self.assertIn("at most 4096 output tokens", wire)
                calls.append(options["wake_turns"])
                return turn(auth, options, prompt)
            with vault.locked(slot, native_model.SIMULATED) as (base, info):
                with patch.object(limits, "operator", return_value=selected):
                    period = focus.Period(slot, base, info, real=False)
                with patch.dict(run.__globals__, runpy=SimpleNamespace(run_path=code)), \
                     patch.dict(trial["launch"].__globals__, turn=capture):
                    status = period.run(run)
                self.assertEqual(calls, [180, 179])
                self.assertEqual(status["closed"]["reason"], "offline")
                self.assertTrue(status["last"]["complete"])
                b = status["last"]["boundary"]
                self.assertEqual((b["max_output"], b["worker_seconds"], b["reason"]),
                                 (4096, 85, "voluntary_final"))
                self.assertTrue(night_review.review(slot, True)["verified"])

    def test_T09_T12_shared_budget_never_granted_by_a_role_hint(self):
        from pisces_h01 import limits, budget, codex_rpc as rpc
        template = (BASE/"thinkers/monolith/shellm.md").read_text().rstrip("\n")
        self.assertTrue(limits.private_shell(template))
        self.assertEqual(limits.worker_timeout(template, True, 7, 85), 85)
        for system, shared, turns in [(template, False, 3), (template, True, 0), (template+" ", True, 1)]:
            with self.assertRaises(Rejected):
                limits.worker_timeout(system, shared, turns, 85)
        for changes in [dict(shared_max_output=15001), dict(shared_timeout=301), dict(max_output=2049),
                        dict(shared_timeout=True)]:
            with self.assertRaises(Rejected):
                limits.Limits(**changes)
        with self.assertRaises(Rejected):
            limits.Limits().narrow(shared_max_output=4096)
        self.assertEqual(limits.Limits().shared_max_output, 2048)
        prompt = dict(system=template, max_output=4096, messages=[dict(role="user", content="Data")])
        rpc.native_prompt(prompt, shared=True)
        with self.assertRaises(Rejected):
            rpc.native_prompt(prompt)
        with self.assertRaises(Rejected):
            rpc.native_prompt(dict(prompt, system=template+"!"), shared=True)
        response = dict(response="accepted", usage=dict(in_tok=400, out_tok=2933, think_tok=2588))
        self.assertEqual(native_model.decode(response,4096,shared=True),response)
        with self.assertRaises(Rejected):
            native_model.decode(response,2048)
        with self.assertRaises(Rejected):
            native_model.decode(response,4096)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            opts = dict(max_output=1600, max_calls=4, max_seconds=400, authorized=True, shared_output=4096)
            with self.assertRaises(Rejected):
                budget.create(base, native_model.SIMULATED, **opts)
            budget.create(base, native_model.SIMULATED, private_session=True, **opts)
            p = base/"llm-adapter.test"
            p.mkdir()
            for system, cap in [("recap",1600), (template+" ",1600), (template,4096)]:
                f = p/"system"
                f.write_text(system)
                _, n, _ = budget.reserve(base, native_model.SIMULATED, 4096, len(system), "synthetic",
                                          adapter_args=["--system-prompt-file",str(f)])
                self.assertEqual(n, cap)

    def test_T09_T12_temporary_override_is_bound_to_the_approved_deadline(self):
        from pisces_h01 import limits
        from pisces_h01.codec import canonical
        settings = dict(until=2150000000,shared_max_output=4096,shared_timeout=85)
        original = limits.Limits()
        raw = canonical(settings).encode()
        policy = limits.for_recovery(original,settings["until"],raw)
        self.assertEqual(policy, limits.Limits(shared_max_output=4096,shared_timeout=85))
        self.assertEqual(original.shared_timeout,63)
        with self.assertRaises(Rejected):
            limits.for_recovery(original,settings["until"]+1,raw)
        with self.assertRaises(Rejected):
            limits.for_recovery(original.narrow(max_output=1800),settings["until"],raw)
        for extra in (dict(shared_requests=181),dict(max_output=4096),dict(shared_timeout=301)):
            with self.assertRaises(Rejected):
                limits.for_recovery(original,settings["until"],canonical(dict(settings,**extra)).encode())

    def test_T08_T09_T11_real_worker_arms_the_requested_deadline(self):
        """No official account. Only the outer launcher and the Codex service are substituted."""
        import io
        import signal
        import sys
        from pisces_h01.codec import canonical
        worker = runpy.run_path(str(BASE/"deploy/chatgpt-probe"))["provider"]
        template = (BASE/"thinkers/monolith/shellm.md").read_text().rstrip("\n")
        saved = signal.getsignal(signal.SIGALRM)
        output, armed = [], []
        def alarm(seconds):
            armed.append(seconds)
            return signal.alarm(seconds)
        def bind(sig, fn):
            return signal.signal(sig, fn)
        fake_signal = SimpleNamespace(alarm=alarm, signal=bind, SIGALRM=signal.SIGALRM)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                env = dict(PATH="/usr/bin:/bin", HOME=tmp, CODEX_HOME=tmp, LANG="C.UTF-8")
                auth = dict(client_env=lambda *_:env, CLI=BASE/"tests/offline-codex", status=lambda _:True)
                for shared, cap, timeout in ((True,4096,85),(False,2048,63),(True,10000,300),(True,15000,300)):
                    prompt = dict(system=template, max_output=cap,
                                  messages=[dict(role="user",content="A synthetic input.")])
                    raw = canonical(dict(pin=native_model.SIMULATED,block=prompt,wake_turns=2,
                                         shared=shared,effort="max",timeout=timeout)).encode()
                    with patch.object(sys,"stdin",SimpleNamespace(buffer=io.BytesIO(raw))), \
                         patch.dict(worker.__globals__,emit=output.append,signal=fake_signal):
                        worker("native",auth)
            self.assertEqual(armed,[85,0,63,0,300,0,300,0])
            self.assertEqual([r["effort"] for r in output],["max","max","max","max"])
            self.assertTrue(all(r["ok"] and r["turns"] == 1 for r in output))
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM,saved)

    def test_T09_T11_T12_five_minutes_respects_expiry_proxy_and_metrics(self):
        from pisces_h01 import limits
        from pisces_h01.codec import canonical
        from sandbox import telemetry
        auth = runpy.run_path(str(BASE/"admin/headlong-h01-chatgpt"))
        endpoint = Path("/run/example/endpoint")
        service = auth["service"]
        settings = canonical(dict(until=950000,shared_max_output=10000,shared_timeout=300)).encode()
        policy = limits.for_recovery(limits.Limits(),950000,settings)
        self.assertEqual((policy.shared_max_output,policy.shared_timeout),(10000,300))
        self.assertEqual(limits.remaining_timeout(300,560),300)
        self.assertEqual(limits.remaining_timeout(300,190),100)
        self.assertEqual(limits.remaining_timeout(63,1000),63)
        self.assertGreater(limits.adapter_seconds(300)-5,357)
        self.assertEqual(limits.adapter_seconds(63),105)
        with self.assertRaises(Rejected):
            limits.remaining_timeout(300,90)
        route = service("ph01-net","route","model-route",endpoint_file=endpoint,worker_seconds=300)
        client = service("ph01-codex","provider","native",endpoint_file=endpoint,worker_seconds=300)
        self.assertIn("RuntimeMaxSec=357",route)
        self.assertIn("RuntimeMaxSec=337",client)
        for v in ("IPAddressDeny=any","IPAddressAllow=localhost","CapabilityBoundingSet="):
            self.assertIn(v,client)
        for seconds in (0,301,True):
            with self.assertRaises(ValueError):
                service("ph01-codex","provider","native",endpoint_file=endpoint,worker_seconds=seconds)
        for op in ("turn","catalog"):
            with self.assertRaises(ValueError):
                service("ph01-codex","provider",op,endpoint_file=endpoint,worker_seconds=300)
        raw = dict(response="A handoff",usage=dict(out_tok=10000,in_tok=3000,think_tok=9980),
                   observed=dict(effort="max",request_ms=302001))
        self.assertEqual(native_model.decode(raw,10000,operator=True,shared=True),raw)
        for bad in [dict(raw,usage=dict(in_tok=2,out_tok=10001)),
                    dict(raw,observed=dict(effort="max",request_ms=390001))]:
            with self.assertRaises(Rejected):
                native_model.decode(bad,10000,operator=True,shared=True)
        entries=[dict(h01_request_ms=302001,h01_effort="max",**raw["usage"])]
        self.assertEqual(telemetry.usage(entries,shared=True)["request_ms"],302001)
        with self.assertRaises(Rejected):
            telemetry.usage(entries)
        rec = dict(checkpoint=1,state="follow",reserved=1,in_tok=3000,out_tok=10000,session={})
        entries[0]["run_id"]="native"
        row = telemetry.measure(rec,[],entries,{"native"})
        telemetry.checked([row],[rec])
        del rec["session"]
        with self.assertRaises(Rejected):
            telemetry.checked([row],[rec])
        with self.assertRaises(Rejected):
            limits.Limits().narrow(shared_timeout=300)
