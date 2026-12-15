"""Tests of evidence identity, bounded support maintenance and temporal perspective."""
from dataclasses import replace
import unittest

from .basis import Atom,Cut,History,Record,Support

A = Atom("time",("briefing","11:20"))
B = Atom("time",("briefing","11:45"))
C = Atom("joined",("file","draft","briefing"))
D = Atom("prepare",("briefing","draft"))
ME = ("self",)
ALL = ("self","reader")
FIRST = Record("mail","letter-1",1,ALL,"report","11:20",(Support(A,1),))
LATER = Record("notice","letter-2",8,ME,"report","11:45",(Support(B,1),),(Cut("letter-1"),))


def direct(ref,atom,origin=None):
    return Record(ref,origin or ref,2,ME,"observation",reasons=(Support(atom,0),))


class Sources(unittest.TestCase):
    def test_long_chronology_keeps_every_reader_at_its_original_version(self):
        h = History().commit(FIRST)
        versions = {}
        for i in range(620):
            uid = "observation:"+str(i)
            h = h.commit(Record(uid,uid,i,ME,"observation"))
            if h.version in (127,128,129,384):
                versions[h.version] = h
        revised = h.commit(LATER)
        for count,older in versions.items():
            self.assertEqual(older.version,count)
            self.assertEqual(older.events,tuple(h.events)[:count])
            self.assertEqual(older.events[-3:],h.events[count-3:count])
            self.assertEqual(older.events[::-14],tuple(reversed(older.events))[::14])
            self.assertEqual(list(older.positions),[e.uid for e in older.events])
            self.assertEqual(older.events[-1].uid,list(reversed(older.positions))[0])
            self.assertTrue(older.ask(A,20).accepted())
            self.assertIsNone(older.read(LATER.uid))
            fork = older.commit(LATER)
            self.assertIsNone(fork.available(FIRST.uid,20))
        self.assertEqual(h.events[-1],revised.events[-2])
        self.assertTrue(h.ask(A,20).accepted())
        self.assertTrue(revised.ask(B,20).accepted())

    def test_change_and_historical_correction(self):
        initial = History().commit(FIRST)
        moved = initial.commit(replace(LATER,reasons=(Support(B,8),),cuts=(Cut("letter-1",8),)))
        corrected = initial.commit(LATER)
        for s in [moved,corrected]:
            self.assertTrue(s.ask(B,10).accepted())
            self.assertTrue(s.ask(A,2,known=1).accepted())
            self.assertTrue(s.ask(A,10,who="reader").accepted())
            self.assertEqual(s.ask(B,10,who="reader").status,"unknown")
            self.assertEqual(s.read("mail"),FIRST)
        self.assertTrue(moved.ask(A,2).accepted())
        self.assertFalse(moved.ask(B,2).accepted())
        self.assertFalse(corrected.ask(A,2).accepted())
        self.assertTrue(corrected.ask(B,2).accepted())

    def test_independent_path_survives_dedup_and_retraction(self):
        chain = History().commit(FIRST)
        self.assertIs(chain.commit(FIRST),chain)
        with self.assertRaises(ValueError):
            chain.commit(replace(FIRST,content="different"))
        chain = chain.commit(replace(FIRST,uid="copy",content="another wording"))
        derived = Record("analysis","reading-2",3,ME,"derived",reasons=(Support(A,1),),
                         based_on=("mail","copy"))
        chain = chain.commit(derived)
        chain = chain.commit(direct("inventory",C)).commit(Record("rule","rule-1",4,ME,
                             "observation",reasons=(Support(D,1,needs=(A,C)),)))
        self.assertEqual(chain.ask(A,6).supporting,(("letter-1",),))
        self.assertEqual(len(chain.ask(D,6).supporting),1)
        alt = chain.commit(direct("independent",A))
        self.assertEqual(len(alt.ask(D,6).supporting),2)
        self.assertTrue(alt.commit(LATER).ask(D,6).accepted())
        self.assertEqual(chain.commit(LATER).ask(D,6).status,"unknown")
        self.assertTrue(chain.ask(D,6).accepted())

    def test_derived_views_do_not_fabricate_sources(self):
        root = History().commit(FIRST)
        first = Record("first","impression",2,ME,"derived",reasons=(Support(C,1),),based_on=("mail",))
        next_one = Record("second","review",3,ME,"derived",reasons=(Support(D,1),),based_on=("first",))
        chain = root.commit(first).commit(next_one)
        self.assertEqual(chain.ask(D,10).supporting,(("letter-1",),))
        revoked = chain.commit(Record("fix","fix-1",4,ME,"observation",cuts=(Cut("impression"),)))
        self.assertEqual(revoked.ask(D,10).status,"unknown")
        self.assertTrue(revoked.ask(A,10).accepted())
        with self.assertRaises(ValueError):
            root.commit(replace(first,audience=("stranger",)))
        with self.assertRaises(ValueError):
            replace(first,kind="proposal",based_on=())

    def test_signed_support_and_branches(self):
        chain = History().commit(FIRST)
        opposite = direct("opposite",A.opposite())
        self.assertEqual(chain.commit(opposite).ask(A,2).status,"conflict")
        self.assertEqual(History().commit(opposite).ask(A,2).status,"opposed")
        self.assertEqual(chain.ask(C,2).status,"unknown")
        self.assertEqual(chain.ask("a question",2).status,"unsupported")
        self.assertEqual(chain.ask(A,2,limit=0).status,"exhausted")
        future = replace(direct("invented",C),kind="assumption")
        with self.assertRaises(ValueError):
            chain.commit(future)
        self.assertTrue(chain.imagine(future).ask(C,2).accepted())
        self.assertNotIn("invented",chain.positions)
        self.assertFalse(chain.ask(C,2).accepted())

    def test_references_are_local_and_obligations_are_distinct(self):
        same = Atom("same",("pen-name","editor"))
        promised = Atom("filed",("minutes",),mode="obligation")
        story = History().commit(direct("known-here",same)).commit(direct("promise",promised))
        story = story.commit(direct("breach",Atom("filed",("minutes",),False)))
        self.assertTrue(story.ask(promised,3).accepted())
        self.assertEqual(story.ask(same,3,who="reader").status,"unknown")
        self.assertEqual(story.ask(Atom("filed",("minutes",)),3).status,"opposed")

    def test_no_bootstrap_from_cycles_or_future_records(self):
        chain = History().commit(Record("loop","loop-r",3,ME,"report",
                               reasons=(Support(A,1,needs=(B,)),Support(B,1,needs=(A,)))))
        self.assertEqual(chain.ask(A,3).status,"unknown")
        now = chain.commit(FIRST)
        self.assertEqual(now.ask(B,3,known=1).status,"unknown")
        self.assertTrue(now.ask(B,3).accepted())
        self.assertEqual(now.ask(B,3,limit=3).status,"exhausted")
        self.assertEqual(now.ask(A,3).supporting,(("letter-1",),))


if __name__=="__main__":
    unittest.main()
