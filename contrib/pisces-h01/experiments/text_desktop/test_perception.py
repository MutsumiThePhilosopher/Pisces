import unittest
from perception import candidates, view, encode
class ProjectionTest(unittest.TestCase):
    def sample(self):
        return {"generation":"g","sequence":5,"focus":"w","focus_epoch":1,"gap":False,
                "screen":{"window":"w","app":"editor","revision":3,"cursor":{"row":12,"column":0,"visible":True},
                          "exited":False,"error":None,"rows":["文"*80]*24},
                "applications":["shell","editor"],"windows":[{"window":"w","app":"editor","revision":3,"exited":False}],
                "events":[{"kind":"screen","seq":4,"window":"other","revision":1,"changed_rows":[1],"rows":{"1":"not in attention metadata"}},
                          {"kind":"screen","seq":5,"window":"w","revision":3,"changed_rows":[2],"rows":{"2":"screen"}}]}
    def test_bounded_view_and_explicit_omissions(self):
        s=view(self.sample(),4096)
        self.assertLessEqual(len(encode(s)),4096)
        self.assertGreater(s["screen"]["omitted"],0)
        self.assertEqual(len(s["screen"]["rows"])+s["screen"]["omitted"],24)
        self.assertIn(12,[i for i,t in s["screen"]["rows"]])
        self.assertTrue(s["untrusted_application_text"])
        self.assertEqual(s["applications"], ["shell","editor"])
        self.assertEqual(s["windows"][0]["window"],"w")
    def test_background_candidate_only_metadata(self):
        c=candidates(self.sample())
        self.assertEqual([x["window"] for x in c],["other","w"])
        self.assertNotIn("not in attention metadata",encode(c).decode())
