"""Closed-loop owner-only display projection on an isolated filesystem."""
import fcntl
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace as Box
import tempfile
import unittest
from unittest.mock import patch

from monitor import readout
from pisces_h01.codec import canonical,hashed
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.policy import Backend,Grant,MIXED
from pisces_h01.continuity.providers.tariff import companion
from sandbox import managed_period as store,period_observer as observer,period_pair


class Protected(unittest.TestCase):
    def test_M12_arbitrary_tool_output_cannot_claim_library_provenance(self):
        from monitor import readout
        import json
        record=dict(type="shell-output",tool="sandbox_job",run_id="run",
                    stdout=json.dumps(dict(page=1,pages=2,untrusted=True,text="untrusted excerpt")))
        projected=readout.products([dict(type="shellm-run",step_id="run"),record])
        self.assertFalse(projected["notes"])

    def test_M12_owner_projection_verbatim_terminal_binding_and_revocation(self):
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
            carry=dict(material=period_pair.ORIGINAL,target=hashed(uuid4()))
            store.save(path,"grant",dict(schema=store.HANDOVER,previous=1,original_guard=hashed(guard),
                   root=mark["root"],authority=asdict(g),carry=carry))
            req=uuid4()
            sid=uuid4()
            item=Box(e=dict(request=req,provider="deepseek",session=sid,role="monolith"),presented=True)
            a=Box(grant=g,active=item,p=Box(real=True,carry=carry,path=path,used=1))
            store.save(path,"reservation-001",dict(grant=g.id,request=req,ordinal=1,
                        policy=g.fingerprint,provider="deepseek",role="monolith"))
            product=observer.Projection(a)
            legacy=Box(grant=g,active=item,p=Box(real=True,carry=dict(carry,material=period_pair.DISPLAY)))
            self.assertFalse(observer.Projection(legacy).enabled)
            def rows():
                return list(readout.owner_entries(base,guard))
            with patch.object(observer,"audience",return_value=carry["target"]), \
                    (base/"guard").open() as guardlock,(path/"grant").open() as active:
                fcntl.flock(guardlock,fcntl.LOCK_EX)
                fcntl.flock(active,fcntl.LOCK_EX)
                product.write(uuid4(),["A completed sentence. A draft"])
                self.assertFalse(rows())
                product.write(req,["第一句。第二", "句"])
                self.assertEqual(rows()[0]["text"],"第一句。第二句")
                self.assertEqual(rows()[0]["state"],"partial")
                self.assertEqual((path/"owner-001").stat().st_mode&0o777,0o600)
                product.next=0
                product.write(req,["第一句。","密码。"])
                self.assertEqual(rows()[0]["text"],"第一句。密码。")
                text="  Two editions. 口令 token 1234567890123 test@example.invalid\nhttps://example.invalid/ 👍 "
                from sandbox.period_flash import Service
                parts=[text[:15]]
                service=Box(a=Box(observer=product),previewing=None)
                product.next=float("inf")
                Service.preview(service,req,parts)
                parts.append(text[15:])
                proof=dict(grant=g.id,request=req,state="rejected",reason="empty_response",
                           usage={"in_tok":1,"out_tok":1},calls=1,retries=0,activity_hash=hashed(req),
                           protocol={"tail":"stop","counts":{"reasoning":len(text.encode())}},
                           remote_end=True,harness_end=True,provider="deepseek")
                store.save(path,"receipt-001",proof)
                product.finish(item,proof)
            row,=rows()
            self.assertTrue(row["final"])
            self.assertEqual(row["state"],"complete")
            self.assertEqual(row["text"],text)
            self.assertIsNone(product.current)
            self.assertIsNone(row["mask"])
            self.assertFalse(any("editions" in x.read_text() for x in path.iterdir() if x.name!="owner-001"))
            record=path/"owner-001"
            original=record.read_bytes()
            item_data=store.read(record)
            item_data.pop("proof")
            for changes in (dict(text=text[:-1]),dict(receipt=None),dict(request=uuid4())):
                modified=dict(item_data,**changes)
                record.write_text(canonical(dict(modified,proof=hashed(modified))))
                self.assertFalse(rows())
            record.write_bytes(original)
            self.assertEqual(rows()[0]["text"],text)
            with patch.object(observer,"audience",return_value=hashed(uuid4())):
                product.finish(item,proof)
            self.assertFalse(product.enabled)
            store.save(path,"owner-revoked",{})
            self.assertFalse(rows())

    def test_projection_never_carries_text_between_requests_or_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            target=hashed(uuid4())
            req=uuid4()
            item=Box(e=dict(request=req,provider="deepseek",role="monolith"),presented=True)
            p=Box(path=path,used=1,real=True,carry=dict(target=target,material=period_pair.ORIGINAL))
            g=Box(id=uuid4(),purpose="private",flash_paid_micro=0)
            a=Box(grant=g,p=p,active=item)
            product=observer.Projection(a)
            proof=dict(grant=g.id,request=req,state="completed",remote_end=True,harness_end=True,
                       provider="deepseek",protocol={"counts":{"reasoning":3}})
            with patch.object(observer,"audience",return_value=target):
                product.current=(uuid4(),["bad"])
                product.finish(item,proof)
                self.assertEqual(store.read(path/"owner-001")["text"],"")
                p.used=2
                item.e["role"]="responder"
                product.current=(req,["bad"])
                product.finish(item,proof)
                self.assertFalse((path/"owner-002").exists())
                item.e["role"]="monolith"
                product.current=(req,["yes"])
                product.finish(item,proof)
                self.assertEqual(store.read(path/"owner-002")["text"],"yes")
                store.save(path,"owner-revoked",{})
                product.current=(req,["bad"])
                product.finish(item,proof)
                self.assertFalse(product.enabled)
                self.assertEqual(store.read(path/"owner-002")["text"],"yes")

    def test_M12_words_and_delimiters(self):
        for v in ("口令。还在等待。","One password. More","A "*40000,
                  "🪼\u200d☁️", "Half a sentence", "  \t\n", "ＡＰＩ＿ＫＥＹ＝example",
                  "https://example.invalid/?token=mock-test-value", "<button>example</button>"):
            self.assertEqual(observer.visible(v),(v,None))
        self.assertEqual(observer.visible("x"*(256*1024+1)),("","size"))

    def test_M12_D06_same_device_previous_block_requires_immutable_chain(self):
        from dataclasses import replace
        from sandbox import period_span as span,period_status
        from pisces_h01.codec import Rejected
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            guard=dict(instance=uuid4())
            mark=dict(schema=store.HANDOVER,guard=hashed(guard),root=uuid4())
            for f in ("incomplete","continuity.owner"):
                store.save(base,f,mark)
            store.save(base,"guard",guard)
            b=companion(10,"private",money=True)
            c=Backend("codex","gpt-6.1-terra","codex_ephemeral",10,b.domains,max_output=15000)
            g=Grant(uuid4(),12345,60000,10,"codex",(c,b),mode="active",purpose="private",
                    policy_version=MIXED,paired_dm=True,flash_paid_micro=23,receive=15000)
            origin=1700000000
            info=dict(previous=5,original_guard=hashed(guard),root=mark["root"],authority=asdict(g),
                      instance=guard["instance"],start=origin+100,end=origin+10800,schema=store.HANDOVER,
                      carry=dict(origin=origin,material=period_pair.DISPLAY,target=hashed(uuid4())))
            path=base/("v2-"+g.id)
            path.mkdir(mode=0o700)
            store.save(path,"grant",info)
            req=uuid4()
            store.save(path,"reservation-001",dict(grant=g.id,request=req,epoch=3,ordinal=1,
                    policy=g.fingerprint,provider="deepseek",model=b.model,role="monolith"))
            r=dict(grant=g.id,request=req,state="completed",remote_end=True,harness_end=True,
                   provider="deepseek",epoch=3,model=b.model)
            store.save(path,"receipt-001",r)
            dig=hashed(uuid4())
            frame=dict(root=mark["root"],grant=g.id,proof=[hashed(r)],digest=dig,
                       report=dict(used=1),confirmed_hash=hashed({}),mail=dict(attempts=0,
                            sent=0,simulated=0,proof=hashed({}),unknown=False))
            store.save(path,"drained",frame)
            store.save(path,"sealed",dict(generation=6,root=mark["root"],digest=dig,ok=True,
                         replay_matches=True,stopped=True,pending={}))
            row=dict(n=1,grant=g.id,request=req,receipt=hashed(r),schema=observer.FORMAT,
                     target=info["carry"]["target"],state="complete",text="One previous paragraph.")
            store.save(path,"owner-001",dict(row,proof=hashed(row)))
            live=replace(g,id=uuid4(),profiles=(c,companion(10,"private",money=True,extended=True)),
                         terra_spent=999)
            terms=dict(schema=span.SCHEMA,id=uuid4(),guard=hashed(guard),previous=g.id,
                       generation=6,until=origin+34000)
            folder=base/("span-"+terms["id"])
            folder.mkdir(mode=0o700)
            store.save(folder,"authority",dict(terms=terms,stamp=hashed(terms),started=origin+2000))
            active=base/("v2-"+live.id)
            active.mkdir(mode=0o700)
            carry=dict(info["carry"],previous=g.id,span=terms["id"],block=1,authority=hashed(terms),
                       until=terms["until"])
            current=dict(info,previous=6,previous_digest=dig,start=origin+2001,end=origin+12801,
                         authority=asdict(live),carry=carry)
            store.save(active,"grant",current)
            def rows():
                return list(readout.owner_entries(base,guard))
            previous,=rows()
            self.assertEqual(previous["text"],row["text"])
            self.assertEqual(previous["entry"],readout.entry_key(g.id,1,req))
            self.assertTrue(previous["final"])
            ctx=period_status.current(base,guard)
            for change in (dict(previous_digest=hashed("stale")),dict(previous=4),dict(end=terms["until"]+1),
                           dict(carry=dict(carry,block=2)),dict(carry=dict(carry,authority=hashed("other")))):
                with self.subTest(changed=list(change)),self.assertRaises(Rejected):
                    list(readout.prior_periods((ctx[0],dict(ctx[1],**change),ctx[2])))
            # A drained foreground can be carried through exactly one successor.
            stop=hashed(uuid4())
            store.save(active,"drained",dict(frame,grant=live.id,digest=stop,proof=[],report=dict(used=0)))
            store.save(active,"sealed",dict(generation=7,root=mark["root"],digest=stop,ok=True,
                         reason="drain",replay_matches=True,stopped=True,pending={}))
            extended=replace(live,id=uuid4(),effort="max",
                       profiles=(c,companion(10,"private",money=True,extended=True,output=15000)))
            updated=dict(terms,id=uuid4(),schema=span.SUCCESSOR,allow=span.FOLLOW,previous=live.id,
                       predecessor_span=terms["id"],generation=7,wide=True,flash_output=15000)
            second=base/("span-"+updated["id"])
            second.mkdir(mode=0o700)
            store.save(second,"authority",dict(terms=updated,stamp=hashed(updated),started=origin+3500))
            latest=base/("v2-"+extended.id)
            latest.mkdir(mode=0o700)
            newcarry=dict(carry,authority=hashed(updated),previous=live.id,span=updated["id"])
            newinfo=dict(current,previous=7,start=origin+3501,previous_digest=stop,
                         authority=asdict(extended),carry=newcarry)
            store.save(latest,"grant",newinfo)
            self.assertEqual(rows(),[previous])
            self.assertEqual(len(list(readout.prior_periods((latest,newinfo,extended)))),2)
            with self.assertRaisesRegex(Rejected,"successor_history"):
                list(readout.prior_periods((latest,newinfo,replace(live,id=extended.id))))
            store.save(path,"owner-revoked",{})
            self.assertEqual(rows(),[])


class VisibleText(unittest.TestCase):
    def test_M12_terms_are_not_credentials(self):
        from sandbox.slack_api import safe_text
        for text in ("The token budget was tight.", "我在研究密码学与历史。", "token 数量如何计算？"):
            self.assertEqual(readout.owner_text(text),(text,None))
            self.assertEqual(safe_text(text,sending=True),text)
        for text in ("token=do-not-display", "token budget: password=do-not-display",
                     "密码学与历史。验证码：123456"):
            self.assertFalse(readout.owner_text(text)[0])
            with self.assertRaises(ValueError):
                safe_text(text,sending=True)

    def test_M12_owner_precision_and_reason(self):
        for text in ("记录用了 210 token。", "A 42 token, bounded observation.", "静夜读书。"):
            self.assertEqual(readout.owner_text(text),(text,None))
        actual,mask=readout.owner_text("值为 1234567890，后面是另一项观察。")
        self.assertIn("后面是另一项观察",actual)
        self.assertNotIn("1234567890",actual)
        self.assertEqual(mask,"identifier")
        for phrase in ("密码\nplease-hide", "authorization: secret", "token=example-value",
                       "https://example.org/?token=example-value", "ＡＰＩ＿ＫＥＹ＝please-hide"):
            self.assertEqual(readout.owner_text(phrase),("","credential"))
        self.assertEqual(readout.owner_text("a\u202eb"),("","control"))
        self.assertEqual(readout.owner_text("雨"*25000),("","size"))
        self.assertIsNone(readout.filtered("记录用了 210 token。"))

    def test_50000_owner_view_preserves_the_filter_and_small_legacy_ceiling(self):
        from sandbox.period_observer import visible
        text="观测值发生变化。"*7000
        self.assertEqual(readout.owner_text(text),("","size"))
        self.assertEqual(readout.owner_text(text,large=True),(text,None))
        self.assertEqual(visible(text+"未完成"),(text+"未完成",None))
        self.assertFalse(readout.filtered(text+"未完成"*5000))
        for suffix in ("密码=example","token=example-value","\u202e","私钥"):
            self.assertFalse(readout.owner_text(text+suffix,large=True)[0])
            self.assertEqual(visible(text+suffix),(text+suffix,None))
        self.assertEqual(readout.owner_text(text*2,large=True),("","size"))
