import tempfile
import unittest
from pathlib import Path

from receipts import Receipts, Stale
from replay import Frame, Presentation, run
from shadow import project, select
from test_shadow import card, unit


class Restart(unittest.TestCase):
    def test_crash_between_receipt_and_settle_counts_once_and_can_resume(self):
        x,y=card("transient","signal"),card("old","past")
        cards=x,y
        units=unit("transient",[x],10,lane="perception"),unit("old",[y],1,lane="thought")
        live=dict(signal=1,past=1)
        d=select(cards,units,live,slots=1,byte_cap=1000)
        scope=("synthetic",)
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"shadow.db"
            r=Receipts(path)
            r.put("shadow",1,d)
            r.acknowledge("shadow",1,d,"terra",authorized=scope,live=live,
                          observed=project(d,scope,live))
            r.close()
            r=Receipts(path)
            try:
                self.assertEqual(r.debt("shadow"),{})
                with self.assertRaises(Stale):
                    r.put("shadow",2,d)
                first=r.settle("shadow",1,d)
                self.assertEqual(first[(scope,"thought")],1)
                self.assertEqual(r.settle("shadow",1,d),first)
                with self.assertRaises(Stale):
                    r.acknowledge("shadow",1,d,"flash",authorized=scope,live=live,
                                  observed=project(d,scope,live))
            finally:
                r.close()
            r=Receipts(path)
            try:
                self.assertEqual(r.debt("shadow"),first)
                rows=run([Frame(cards,units,live,1,1000,(Presentation("terra",scope),))]*3,
                         r,"shadow",initial_generation=1)
                self.assertEqual([x["selected"] for x in rows],[["transient"],["transient"],["old"]])
            finally:
                r.close()


    def test_private_receipt_does_not_age_a_shared_lane(self):
        a,b=card("public","shared"),card("private","local",("private",))
        live=dict(shared=1,local=1)
        d=select([a,b],[unit("shared",[a],1,lane="recall"),
                        unit("local",[b],2,scope=("private",))],live,slots=1,byte_cap=1000)
        r=Receipts(":memory:")
        try:
            r.put("shadow",1,d)
            r.acknowledge("shadow",1,d,"owner",authorized=["private"],live=live,
                          observed=project(d,["private"],live))
            self.assertEqual(r.settle("shadow",1,d)[(("synthetic",),"recall")],0)
        finally:
            r.close()
