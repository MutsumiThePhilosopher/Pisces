"""Repeated file descriptions follow only the confirmed active model prefix."""
import unittest
from copy import deepcopy

from pisces_h01.codec import Rejected, canonical
from pisces_h01.continuity.providers import increment as diff


class Prefix(unittest.TestCase):
    def state(self, n=7, **kw):
        caps=dict(private_files="read using stdin",public_https="public documents",
            originals=dict(files=["a.csv","b.xlsx"],directory="/lab/originals"),
            open_submissions=n,bash=True,public_limit=2)
        caps.update(kw)
        return dict(schema="pisces.input/2",role="monolith",
                    orientation=dict(observed_ms=124-n,available=caps))

    def test_warm_counter_edit_deletion_and_lossless_confirmation(self):
        old,new=self.state(),self.state(5,public_limit=0)
        del diff.capabilities(new)["public_https"]
        snapshot=canonical([old,new])
        change=diff.state_delta(old,new)
        self.assertEqual(canonical([old,new]),snapshot)
        self.assertNotIn("a.csv",canonical(change))
        self.assertNotIn("public_https",canonical(change))
        self.assertEqual(diff.capabilities(change),
                dict(bash=True,public_limit=0,open_submissions=5,unchanged=["private_files","originals"]))
        frame=lambda data,i:dict(role="user",content=canonical(dict(segment="s",
                    after=i,through=i+1,input=[diff.write(data)])))
        messages=[frame(old,0),frame(change,1)]
        self.assertEqual(diff.read(diff.confirmed(messages)),new)
        edit=self.state(4,originals=dict(files=["replacement.csv"]),bash=False)
        edited=diff.state_delta(new,edit)
        self.assertIn("replacement.csv",canonical(edited))
        self.assertFalse(diff.capabilities(edited)["bash"])
        self.assertEqual(diff.read(diff.confirmed(messages+[frame(edited,2)])),edit)
        empty=self.state(2)
        del diff.capabilities(empty)["originals"]
        cold=diff.state_delta(edit,empty)
        self.assertNotIn("originals",canonical(cold))
        self.assertEqual(diff.state_apply(edit,diff.write(cold)),empty)
        self.assertEqual(diff.state_apply(None,diff.write(empty)),empty)

    def test_no_ambient_inheritance_and_no_counter_or_permission_reference(self):
        old=self.state()
        change=diff.state_delta(old,self.state(2))
        for bad in (["open_submissions"],["public_limit"],["bash"],[],
                    ["originals","originals"],["unrelated"],["originals","private_files"],None):
            delta=deepcopy(change)
            diff.capabilities(delta)["unchanged"]=bad
            with self.assertRaises(Rejected):
                diff.state_apply(old,diff.write(delta))
        with self.assertRaises(Rejected):
            diff.state_apply(None,diff.write(change))
        del change["unchanged"]
        with self.assertRaises(Rejected):
            diff.state_apply(None,diff.write(change))
        with self.assertRaises(Rejected):
            diff.state_delta(old,self.state(2,unchanged=["originals"]))
