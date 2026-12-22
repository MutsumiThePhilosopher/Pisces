"""Mixed source tree is not a mixed capability grant."""
import unittest
from types import SimpleNamespace
from pisces_h01.codec import Rejected
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.parked_read import eligible
from continuity_fixture import AsyncCase

class SignedBoundaries(unittest.TestCase):
    def test_scoped_projection_with_recall_stays_rejected(self):
        with self.assertRaisesRegex(Rejected,"common_projection_scope"):
            Scheduling(image_cognition=True,broadcast=True,image_recall=True,common_projection=True)

class SideBoundaries(AsyncCase):
    def test_image_and_paired_never_admit_parked_read(self):
        async def run(j,tid,g,p):
            # actual synthetic Gateway/grant, side mode's static eligibility.
            self.assertFalse(eligible(SimpleNamespace(g=g,h=SimpleNamespace(outer=None))))
        from deep_fixture import profile
        self.drive(run,profile=profile(),scheduling=Scheduling(image_cognition=True),options=dict(workspace=True))

    def test_scoped_common_projection_still_refuses_parked_side(self):
        from continuity_fixture import Provider
        from deep_fixture import profile
        from pisces_h01.continuity.policy import Backend
        async def run(j,tid,g,p):
            self.assertTrue(g.common_attention)
            self.assertFalse(eligible(SimpleNamespace(g=g,h=SimpleNamespace(outer=None))))
        self.drive(run,profile=profile(),extra=(Provider(Backend("codex","gpt-offline-terra","codex_ephemeral",15,("synthetic",),max_output=10000)),),
                   scheduling=Scheduling(image_cognition=True,broadcast=True,image_recall=False,common_projection=True),
                   options=dict(workspace=True,common_attention=True))
