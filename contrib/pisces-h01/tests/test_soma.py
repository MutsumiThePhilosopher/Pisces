import concurrent.futures
import json
from support import Case
from test_prediction import forecast, result
from pisces_h01 import budget, soma
from pisces_h01.runtime import replay
from pisces_h01.store import state_digest


def protect(native, control, calls=10):
    budget.create(control.directory, "offline-h01", max_calls=calls, max_output=512, max_seconds=300)
    native.env.update(HEADLONG_H01_CONTROL=str(control.directory),
                      HEADLONG_HOME=str(native.id / ".shellm"), LLM_ADAPTER=str(budget.GATE))


class Soma(Case):
    def call(self):
        return self.native.call("llm", "-m", "offline-h01", "local budget test", check=False)

    def test_T09_actual_limits_pause_resume_and_concurrent_callers(self):
        with self.open() as r:
            soma.sample(r)
            unknown = soma.latest(r.db)
            self.assertEqual(unknown["pressure"], "unknown")
            self.assertEqual(unknown["readings"]["model"]["error"], "unknown")
            self.assertEqual(unknown["readings"]["tokens_used"]["error"], "unknown")
            self.assertGreater(unknown["readings"]["free_bytes"]["value"], 0)
            protect(self.native, self.control, calls=3)
            soma.sample(r)
            self.assertEqual(soma.latest(r.db)["pressure"], "normal")
            pid = forecast(r, {"matcher": "resource/v1", "object": "calls_remaining",
                               "op": "le", "threshold": 2})
            budget.pause(self.control.directory)
            self.assertNotEqual(self.call().returncode, 0)
            self.assertEqual(budget.snapshot(self.control.directory)["calls_used"], 0)
            soma.sample(r)
            self.assertEqual(soma.latest(r.db)["pressure"], "blocked")
            budget.pause(self.control.directory, False)
            answer = self.call()
            self.assertEqual(answer.returncode, 0, answer.stderr[-300:])
            self.clock.advance(500)
            r.resource("calls_remaining")
            self.assertEqual(result(r, pid)["status"], "verified")
            soma.sample(r)
            low = soma.latest(r.db)
            self.assertEqual(low["pressure"], "low")
            self.assertEqual(low["readings"]["calls_remaining"]["value"], 2)
            self.assertEqual(low["readings"]["model"]["value"], "ok")
            with concurrent.futures.ThreadPoolExecutor(5) as pool:
                codes = list(pool.map(lambda _: self.call().returncode, range(5)))
            self.assertEqual(codes.count(0), 2)
            self.assertEqual(len(self.native.requests("auxiliary")), 3)
            self.assertEqual(budget.snapshot(self.control.directory)["calls_remaining"], 0)
            soma.sample(r)
            self.assertEqual(soma.latest(r.db)["pressure"], "blocked")
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])
            self.assertEqual(len(self.native.requests("auxiliary")), 3)

    def test_T09_simulated_marked_not_objective_and_unknown_missing(self):
        with self.open() as r:
            pid = forecast(r, {"matcher": "resource/v1", "object": "calls_remaining",
                               "op": "le", "threshold": 5})
            self.clock.advance(20)
            soma.sample(r, simulated={"free_bytes": 1, "calls_remaining": 2})
            last = soma.latest(r.db)
            self.assertTrue(last["simulated"])
            self.assertEqual(last["pressure"], "low")
            self.assertEqual(last["readings"]["free_bytes"]["sensor"], "simulation")
            self.clock.advance(3000)
            r.tick()
            self.assertEqual(result(r, pid)["status"], "expired_unobserved")
            self.assertEqual(state_digest(r.db), replay(self.control)["digest"])
