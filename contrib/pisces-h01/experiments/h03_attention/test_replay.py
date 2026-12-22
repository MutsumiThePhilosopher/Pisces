import unittest

from receipts import Receipts
from replay import Frame, Presentation, run
from test_shadow import card, unit


class Replay(unittest.TestCase):
    def test_interruptions_do_not_advance_debt_and_low_lane_resumes(self):
        a,b=card("busy","external"),card("pending","memory")
        slots=1
        cards=(a,b)
        units=(unit("busy",[a],10,lane="perception"),unit("pending",[b],1,lane="continuation"))
        live=dict(external=1,memory=1)
        terra=Presentation("terra",("synthetic",))
        flash=Presentation("flash",("synthetic",))
        stale=Presentation("terra",("synthetic",),dict(external=2,memory=1))
        frames=[Frame(cards,units,live,slots,2000,x) for x in
                ((terra,flash,terra),(stale,),(),(terra,),(flash,),(terra,))]
        r=Receipts(":memory:")
        try:
            rows=run(frames,r,"synthetic")
            self.assertEqual(rows[0]["presented"],["flash","terra"])
            self.assertEqual(rows[1]["withheld"],["terra"])
            self.assertEqual(rows[1]["debt"],rows[0]["debt"])
            self.assertEqual(rows[2]["debt"],rows[0]["debt"])
            self.assertEqual([row["selected"] for row in rows],
                             [["busy"],["busy"],["busy"],["busy"],["busy"],["pending"]])
            self.assertEqual(rows[-1]["debt"][0],(("synthetic",),"continuation",0))
        finally:
            r.close()


if __name__=="__main__":
    unittest.main()
