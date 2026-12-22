"""A paired responder receives a retry notice before any output or usage.

Exercise the ephemeral client, native reply, journal and local Slack fixture.
"""

import json
import tempfile
from pathlib import Path

import test_managed_direct as direct
from continuity_fixture import AsyncCase
from test_window_ladder import synthetic

from pisces_h01.continuity.cognitiond import needs_reconciliation
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.compat import Ephemeral
from sandbox.continuity_vault import unsettled


class ResponseRetry(AsyncCase):
    setUp = direct.Direct.setUp
    post = direct.Direct.post
    count = direct.Direct.count

    def test_terra_retry_notice_fails_reply_without_resubmit_or_slack_post(self):
        async def run(journal, thread, gate, provider):
            captures = []
            with tempfile.TemporaryDirectory() as temp:
                prepare = synthetic(Path(temp), ["Unused response."], captures)

                def command():
                    args = prepare()
                    path = captures[-1] / "synth.json"
                    spec = json.loads(path.read_text())
                    spec["retry_notice"] = True
                    path.write_text(json.dumps(spec))
                    return args

                gate.providers["codex"] = Ephemeral(
                    gate.grant, {"namespace": command}, None
                )
                async with Host(gate, self.native) as host:
                    dm = Paired(host, self.store, self.start)
                    key = self.post("Is the weather still changing?")
                    self.assertEqual(await dm.poll(), key)
                    await dm.respond()
                    self.assertEqual(len(captures), 1)
                    self.assertTrue((captures[0] / "turn.json").is_file())
                    self.assertEqual((captures[0] / "retry-count").read_text(), "1")
                    (unit,) = [v.data for v in journal.items("unit").values()]
                    self.assertEqual(unit["role"], "responder")
                    rec = unit["receipt"]
                    self.assertEqual(rec["reason"], "provider_internal_retry")
                    self.assertEqual((rec["state"], rec["retries"]), ("unknown", 1))
                    self.assertEqual((rec["first_ms"], rec["usage"]), (None, None))
                    self.assertFalse(rec["remote_end"])
                    self.assertEqual(
                        (unit["state"], unit["accounting"]), ("unknown", "unknown")
                    )
                    self.assertTrue(needs_reconciliation(journal))
                    ticket = journal.get("reply", key).data
                    self.assertEqual(
                        (ticket["state"], ticket["reason"]), ("failed", "no_completion")
                    )
                    self.assertFalse(dm.ready())
                    self.assertIsNone(await dm.respond())
                    self.assertEqual(len(captures), 1)
                    self.assertEqual(self.count(), 0)
                    self.assertFalse(self.native.rows("delivery"))
                    self.assertFalse(
                        any(m == "chat.postMessage" for m, _ in self.web.calls)
                    )
                    self.assertEqual(len(self.native.rows("message")), 1)
                    check = replay(self.control)
                    self.assertEqual(check.checksum(), journal.checksum())
                    remaining = unsettled(check)
                    self.assertEqual(remaining["unit"], [unit["request"]])
                    self.assertEqual(remaining["unmetered"], [unit["request"]])
                    self.assertFalse(
                        remaining["part"] or remaining["action"] or remaining["reply"]
                    )

        self.drive(
            run,
            paired_dm=True,
            duration=720000,
            inactivity_ms=300000,
            options={"workspace": True},
        )
