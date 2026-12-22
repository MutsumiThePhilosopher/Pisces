"""Deterministic stress: no overfill, half-core, ghost child, or cross-scope projection."""
import random
import unittest

from shadow import encode, project, select
from test_shadow import card, unit


class Pressure(unittest.TestCase):
    def test_300_seeded_layouts(self):
        rng=random.Random(6724)
        for _ in range(300):
            slots=rng.randrange(0,9)
            cap=rng.randrange(0,1350)
            cards,units,live=[],[],{}
            for n in range(rng.randrange(1,9)):
                scope=("private",) if rng.random()<.3 else ("synthetic",)
                width=rng.randrange(1,4)
                pair=[card(f"c{n}.{i}",f"r{n}.{i}",scope) for i in range(width)]
                for c in pair:
                    c["body"]["text"]+="x"*rng.randrange(90)
                    live[c["refs"][0]]=1 if rng.random()>.13 else 2
                u=unit(f"u{n}",pair,rng.random(),scope=scope)
                units.append(u)
                cards.extend(pair)
                if rng.random()<.5:
                    x=card(f"x{n}",f"o{n}",scope)
                    cards.append(x)
                    units.append(unit(f"o{n}",[x],rng.random(),u.id,scope))
                    live[f"o{n}"]=1
            d=select(cards,units,live,slots=slots,byte_cap=cap)
            group_ids={x["id"] for x in d["selected"]}
            batch=[c for x in d["selected"] for c in x["cards"]]
            self.assertLessEqual(len(batch),slots)
            if batch:
                self.assertLessEqual(len(encode(batch)),cap)
            original={u.id:u for u in units}
            for x in d["selected"]:
                self.assertEqual(tuple(c["id"] for c in x["cards"]),original[x["id"]].cards)
                if x["parent"]:
                    self.assertIn(x["parent"],group_ids)
                self.assertTrue(all(live[r]==v for r,v in x["roots"]))
            for allowed in ("synthetic","private"):
                view=project(d,[allowed],live)
                self.assertTrue(all(set(x["scope"])<={allowed} for x in view))
            shuffled=list(units)
            rng.shuffle(shuffled)
            self.assertEqual(d,select(cards,shuffled,live,slots=slots,byte_cap=cap))


if __name__=="__main__":
    unittest.main()
