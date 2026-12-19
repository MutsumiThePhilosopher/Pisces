"""Closed-loop owner-only display projection on an isolated filesystem."""
import fcntl
import os
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace as Box
import tempfile
import unittest
from unittest.mock import patch

from monitor import readout
from pisces_h01.codec import hashed
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.policy import Backend,Grant,MIXED
from pisces_h01.continuity.providers.tariff import companion
from sandbox import managed_period as store,period_observer as observer,period_pair


class Protected(unittest.TestCase):
    def test_M12_owner_projection_filter_terminal_binding_and_revocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            b=companion(10,"private",money=True)
            c=Backend("codex","gpt-6.1-terra","codex_ephemeral",10,b.domains,max_output=15000)
            g=Grant(uuid4(),12345,60000,10,"codex",(c,b),mode="active",purpose="private",
                    policy_version=MIXED,paired_dm=True,flash_paid_micro=23,receive=15000)
            path=base/("v2-"+g.id)
            path.mkdir(mode=0o700)
            guard=dict(instance=uuid4())
            store.save(base,"guard",guard)
            mark=dict(schema=store.HANDOVER,guard=hashed(guard),root=uuid4())
            for f in ("incomplete","continuity.owner"):
                store.save(base,f,mark)
            carry=dict(material=period_pair.DISPLAY,target=hashed(uuid4()))
            store.save(path,"grant",dict(schema=store.HANDOVER,previous=1,original_guard=hashed(guard),
                   root=mark["root"],authority=asdict(g),carry=carry))
            req=uuid4()
            sid=uuid4()
            item=Box(e=dict(request=req,provider="deepseek",session=sid),presented=True)
            a=Box(grant=g,active=item,p=Box(real=True,carry=carry,path=path,used=1))
            store.save(path,"reservation-001",dict(grant=g.id,request=req,ordinal=1,
                        policy=g.fingerprint,provider="deepseek",role="monolith"))
            product=observer.Projection(a)
            def rows():
                return list(readout.owner_entries(base,guard))
            with patch.object(observer,"audience",return_value=carry["target"]), \
                    (base/"guard").open() as guardlock,(path/"grant").open() as active:
                fcntl.flock(guardlock,fcntl.LOCK_EX)
                fcntl.flock(active,fcntl.LOCK_EX)
                product.write(uuid4(),["A completed sentence. A draft"])
                self.assertFalse(rows())
                product.write(req,["第一句。第二", "句"])
                self.assertEqual(rows()[0]["text"],"第一句。")
                self.assertEqual(rows()[0]["state"],"partial")
                self.assertEqual((path/"owner-001").stat().st_mode&0o777,0o600)
                product.next=0
                product.write(req,["第一句。","密码。"])
                self.assertEqual(rows()[0]["state"],"withheld")
                self.assertNotIn("密码",(path/"owner-001").read_text())
                msg=dict(role="assistant",reasoning_content="A comparison. Two editions.")
                item.provider=Box(transcripts={sid:Box(origin=req,messages=[msg])})
                proof=dict(grant=g.id,request=req,state="completed",remote_end=True,
                           harness_end=True,provider="deepseek")
                store.save(path,"receipt-001",proof)
                product.finish(item,proof)
            row,=rows()
            self.assertTrue(row["final"])
            self.assertEqual(row["state"],"complete")
            self.assertEqual(row["text"],msg["reasoning_content"])
            self.assertFalse(any("editions" in x.read_text() for x in path.iterdir() if x.name!="owner-001"))
            with patch.object(observer,"audience",return_value=hashed(uuid4())):
                product.finish(item,proof)
            self.assertFalse(product.enabled)
            store.save(path,"owner-revoked",{})
            self.assertFalse(rows())

    def test_M12_words_and_delimiters(self):
        for v in ("口令。还在等待。","One password. More","A "*40000):
            self.assertEqual(observer.visible(v,False),("",True))
        self.assertEqual(observer.visible("One. The second is unfinished",False),("One.",False))
        self.assertEqual(observer.visible("Half a sentence",False),("",False))
        self.assertEqual(observer.visible("The end",True),("The end",False))
