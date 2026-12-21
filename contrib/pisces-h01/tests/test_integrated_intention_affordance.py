"""Actual managed overlay preparation, no dispatcher or provider call."""
from pathlib import Path
from continuity_fixture import AsyncCase
from pisces_h01.continuity.native import prepare
from pisces_h01.continuity.threads import Threads
from pisces_h01 import budget

class Affordance(AsyncCase):
    def test_managed_overlay_optional_capture_source_and_clear(self):
        async def run(j,tid,g,p):
            repo=budget.BASE
            stock=(repo/"thinkers/monolith/prompt.md").read_bytes()
            continuous=(repo/"thinkers/continuous/prompt.md").read_text()
            old="`continuity keep` accepts JSON on stdin. `continuity help` describes the fields, revision checks and recording syntax."
            new="Use `continuity keep` if useful: JSON on stdin (`goal`, `next_action`, `questions`, `position`). `continuity help`."
            self.assertLessEqual(len(new),len(old))
            self.assertEqual(continuous.count(new),1)
            self.assertNotIn(old,continuous)
            prepare(self.native,self.control,g.controls)
            overlay=Path(self.native.env["THINKERS_DIR"])/"monolith/prompt.md"
            self.assertEqual(overlay.read_text(),continuous)
            self.assertEqual((repo/"thinkers/monolith/prompt.md").read_bytes(),stock)
            ts=Threads(j)
            ref=ts.revise(tid,ts.get(tid)[0].version,{"goal":"A real signed intention","next_action":"Continue later","questions":["Which observation?"]})
            self.assertEqual(ts.get(tid)[0].data["goal"],"A real signed intention")
            current=ts.get(tid)[0].version
            ts.revise(tid,current,{"goal":None,"next_action":None,"questions":[]})
            self.assertIsNone(ts.get(tid)[0].data["next_action"])
            self.assertIsNone(ts.get(tid)[0].data["goal"])
            self.assertFalse(p.calls)
        self.drive(run)
