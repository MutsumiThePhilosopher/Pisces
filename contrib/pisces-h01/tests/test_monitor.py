"""Operator observation only. Exercise real signatures and HTTP over private Unix sockets."""
import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import unittest

from cryptography.hazmat.primitives import hashes,serialization
from cryptography.hazmat.primitives.asymmetric import ec,utils

from monitor import readout,web


class Monitor(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(self.tmp.cleanup)
        self.now=100
        self.file=Path(self.tmp.name)/"device"
        self.site="192.0.2.24"
        self.g=web.Gate(self.site,"100.64.5.6:8771",hashlib.sha256(b"owner").hexdigest(),
                        self.file,lambda:self.now)
        self.key=ec.generate_private_key(ec.SECP256R1())
        self.point=self.key.public_key().public_bytes(serialization.Encoding.X962,serialization.PublicFormat.UncompressedPoint)
        self.allow=hashlib.sha256(self.point).hexdigest()[:32]

    def sign(self,nonce,entry=None):
        value=web.PREFIX+self.site.encode()+b"\n"+nonce.encode()
        if entry:
            value+=b"\nprovider-entry/"+entry.encode()
        r,s=utils.decode_dss_signature(self.key.sign(value,ec.ECDSA(hashes.SHA256())))
        return json.dumps(dict(nonce=nonce,key=self.point.hex(),proof=f"{r:064x}{s:064x}",
                               **({"entry":entry} if entry else {}))).encode()

    def test_T12_key_scope_single_read_expiry_revocation(self):
        self.assertFalse(self.g.check(self.sign(self.g.issue())))
        self.file.write_text(self.allow)
        message=self.sign(self.g.issue())
        self.assertTrue(self.g.check(message))
        self.assertFalse(self.g.check(message))
        message=self.sign(self.g.issue())
        self.now+=31
        self.assertFalse(self.g.check(message))
        message=self.sign(self.g.issue())
        bad=json.loads(message)
        bad["proof"]="00"*64
        self.assertFalse(self.g.check(json.dumps(bad)))
        self.assertFalse(self.g.check(message))
        self.file.write_text("0"*32)
        self.assertFalse(self.g.check(self.sign(self.g.issue())))
        self.assertTrue(self.g.private(0,["owner"]))
        self.assertFalse(self.g.private(1,["owner"]))
        self.assertFalse(self.g.private(0,["stranger"]))
        self.assertFalse(self.g.private(0,["owner","owner"]))
        for _ in range(400):
            self.g.issue()
        self.assertEqual(len(self.g.pending),256)

    def test_T12_real_http_private_route_and_one_proof(self):
        path=str(self.file.with_name("listener"))
        listen=socket.socket(socket.AF_UNIX)
        listen.bind(path)
        listen.listen(8)
        reads=[]
        def snapshot():
            reads.append(True)
            return b'{"mark":"protected"}'
        s=web.Web(listen,self.g,False,snapshot)
        thread=threading.Thread(target=s.serve_forever,kwargs={"poll_interval":.02},daemon=True)
        thread.start()
        self.addCleanup(s.server_close)
        self.addCleanup(s.shutdown)

        def go(path,method="GET",body=b"",host=None,origin=None,headers=""):
            with socket.socket(socket.AF_UNIX) as c:
                c.settimeout(3)
                c.connect(s.server_address)
                h=(f"{method} {path} HTTP/1.1\r\nHost: {host or self.site}\r\n"
                   f"Origin: https://{origin or self.site}\r\nContent-Type: application/json\r\n"
                   f"Content-Length: {len(body)}\r\n{headers}\r\n")
                c.sendall(h.encode()+body)
                with c.makefile("rb") as fd:
                    raw=fd.read()
            return int(raw.split()[1]),raw

        for route in web.ASSETS:
            code,raw=go(route)
            self.assertEqual(code,200)
            self.assertIn(b"private, no-store",raw)
            self.assertIn(b"frame-ancestors 'none'",raw)
        self.assertEqual(go("/api/pulse",headers="Tailscale-User-Login: owner\r\n")[0],401)
        self.assertEqual(go("/api/challenge",host="wrong")[0],403)
        self.assertEqual(go("/api/pulse",origin="other")[0],403)
        self.assertEqual(go("/api/pulse",headers="Sec-Fetch-Site: cross-site\r\n")[0],403)
        self.assertEqual(go("/api/pulse","POST",b"{}")[0],401)
        self.assertEqual(go("/../readout.py")[0],404)
        self.assertEqual(go("/api/pulse","POST",b"x"*1024)[0],400)
        self.assertEqual(go("/api/pulse","POST",b"{}",headers="Content-Length: 2\r\n")[0],400)
        self.assertFalse(reads)
        self.file.write_text(self.allow)
        nonce=json.loads(go("/api/challenge")[1].split(b"\r\n\r\n")[1])["nonce"]
        signed=self.sign(nonce)
        code,raw=go("/api/pulse","POST",signed)
        self.assertEqual(code,200)
        self.assertIn(b"protected",raw)
        self.assertEqual(go("/api/pulse","POST",signed)[0],401)
        self.assertEqual(reads,[True])
        details=[]
        target=hashlib.sha256(bytes.fromhex(self.allow)).hexdigest()
        ident="a"*64
        def entry(e,t):
            details.append((e,t))
            return dict(n=3,text="test" if len(details)==1 else "test product",
                        final=len(details)>1,state="partial" if len(details)==1 else "complete")
        s.entry_readout=entry
        self.assertEqual(go("/api/entry")[0],404)
        self.assertEqual(go("/api/entry","POST",self.sign(self.g.issue()))[0],401)
        self.assertEqual(go("/api/pulse","POST",self.sign(self.g.issue(),ident))[0],401)
        substituted=json.loads(self.sign(self.g.issue(),ident))
        substituted["entry"]="b"*64
        self.assertEqual(go("/api/entry","POST",json.dumps(substituted).encode())[0],401)
        self.assertFalse(details)
        signed=self.sign(self.g.issue(),ident)
        code,raw=go("/api/entry","POST",signed)
        self.assertEqual(code,200)
        self.assertIn(b"private, no-store",raw)
        self.assertIn(b"application/x-ndjson",raw)
        frames=raw.split(b"\r\n\r\n")[1].splitlines()
        self.assertEqual([json.loads(x)["state"] for x in frames],["partial","complete"])
        self.assertEqual(details,[(ident,target)]*2)
        self.assertEqual(go("/api/entry","POST",signed)[0],401)
        self.file.unlink()
        self.assertEqual(go("/api/entry","POST",self.sign(self.g.issue(),ident))[0],401)

    def test_T12_explicit_notes_only_no_prompts_credentials_or_dialog(self):
        def p(typ,**extra):
            return dict(type=typ,run_id="r",**extra)
        record=dict(page=1,pages=3,text="the first page",untrusted=True)
        webdata=dict(url="https://www.example.com",title="a",text="an excerpt",page=2,more=False,
                     truncated=False,links=[],untrusted=True,status="ok")
        steps=[p("shellm-run",step_id="r"),p("prompt",content="hidden"),
               p("thought",source="monolith",content="an explicit note"),
               p("observation",source="responder",content="hidden"),
               p("message",content="hidden"),p("reasoning",content="hidden"),
               p("thought",source="monolith",content="password=hidden"),
               p("h01",kind="h01.web.received",step_id="ref",producer="observer",mode="actual",
                 payload=dict(digest=readout.hashed(webdata),status="ok")),
               p("shell-output",stdout="\n".join(["hidden",json.dumps(record),json.dumps(webdata),
                    json.dumps(dict(webdata,text="hidden",receipt="ref")),
                    json.dumps(dict(webdata,receipt="ref",web_reads_left=2,block_reads_left=0)),
                    json.dumps(dict(webdata,receipt="ref")),
                    json.dumps(dict(record,cmd="hidden",text="hidden"))])),
               p("h01",kind="h01.belief.revised",payload=dict(changes=[dict(
                   before="unknown",after="contested",snapshot="hidden")])),
               p("h01",kind="h01.prediction.resolved",payload=dict(status="contradicted")),
               p("final",content="left open",thought="hidden")]
        result=readout.recheck(readout.products(steps))
        self.assertEqual([x["kind"] for x in result["notes"]],["thought","book","web","final"])
        self.assertTrue(result["withheld"])
        self.assertEqual(result["changes"],[["unknown","contested"],["forecast","contradicted"]])
        self.assertNotIn("hidden",str(result))
        self.assertNotIn("https",str(result))
        self.assertIsNone(readout.excerpt("fish@example.org"))
        self.assertIsNone(readout.excerpt("a\u202eb"))
        self.assertIsNone(readout.excerpt("code "+"a"*52))
        self.assertEqual(len(readout.excerpt("湖"*3900,50)),50)

    def test_T12_mask_citations_before_excerpt_and_keep_authored_notes(self):
        url="https://example.org/field?view=plain"
        ref="17e8d0c2-54b4-4f62-b332-8b5249d0c2e1"
        digest="a1"*32
        entry="对照 "+url+" 与 "+ref+" 摘要 "+digest
        self.assertEqual(readout.excerpt(entry),"对照 〔链接已隐藏〕 与 〔标识已隐藏〕 摘要 〔标识已隐藏〕")
        self.assertNotIn("http",readout.excerpt(entry,8))
        for invalid in (url,digest,ref,"code "+"z"*48,"password=hiding "+url,url+"?token=hiding",
                        "授权码 "+url,entry+"\nmail@example.org",entry+"\u200d",url+" 123456789",
                        "别名 https：//example.org",entry+" cookie",entry+" 口令"):
            self.assertIsNone(readout.excerpt(invalid))
        steps=[dict(type="shellm-run",step_id="r")]
        for i in range(1,90):
            steps.append(dict(type="shell-output",run_id="r",stdout=json.dumps(
                dict(page=i,pages=99,untrusted=True,text="水"*900))))
            if i==5:
                steps.append(dict(type="action",run_id="r",source="monolith",content="先看下一节。"))
        steps.extend(dict(type=k,run_id="r",source="monolith",content=entry+"\n"+"湖"*2000)
                     for k in ("thought","observation","final"))
        card=readout.recheck(readout.products(steps,3500))
        notes=card["notes"]
        self.assertEqual(set(x["kind"] for x in notes),{"thought","action","observation","book","final"})
        self.assertLessEqual(len(notes),15)
        self.assertLessEqual(sum(len(x["text"]) for x in notes),3500)
        self.assertTrue(card["withheld"])
        self.assertEqual(notes[-1]["kind"],"final")
        self.assertEqual(notes[-4]["page"],89)
        self.assertTrue(all(x["masked"] and x["cut"] for x in notes[-3:]))
        for value in ("https","example.org",digest,ref):
            self.assertNotIn(value,str(card))

    def test_T09_T11_active_pending_and_closed_are_distinct(self):
        s=dict(active=True,real=True,closed=None,issue=None,pending=True,start=12,until=1400,
               rest_seconds=300,completed=0,previous=1,requests=20,reserved=3,limit=6,attempted=1,
               private_dm=dict(received=1,delivered=1,interval_s=2,last=dict(finished=23,private="hidden")))
        data=readout.build(s,100,dict(kind="wake",start=54,times=[56]),{})
        self.assertEqual(data["status"],"wake")
        self.assertTrue(data["eligible"])
        self.assertNotIn("hidden",str(data))
        self.assertFalse(readout.build(s,1100,None,{})["eligible"])
        s.update(active=False,closed=dict(reason="incomplete",ended=1024),pending=False)
        d=readout.build(s,1100,None,{})
        self.assertEqual((d["status"],d["stop"],d["due"]),("stopped","incomplete",None))
        s["pending"]=True
        self.assertEqual(readout.build(s,1100,None,{})["status"],"review")
        self.assertRaises(Exception,readout.sealed,[],0)

    def test_T09_T12_per_call_allowlist_and_consistency(self):
        steps=[dict(type="shellm-run",step_id="one")]
        raw=[dict(run_id="one",in_tok=10,out_tok=6,think_tok=4,h01_effort="max",
                  h01_request_ms=364000,private="hidden"),
             dict(in_tok=12,out_tok=3,think_tok=0,h01_effort="high",h01_request_ms=1333),
             dict(run_id="one",in_tok=15,out_tok=4)]
        row=dict(native=readout.telemetry.usage([raw[0],raw[2]],shared=True),
                 auxiliary=readout.telemetry.usage([raw[1]]))
        items=readout.samples(steps,raw)
        self.assertNotIn("hidden",str(items))
        self.assertNotIn("one",json.dumps(items))
        self.assertEqual(readout.check_samples(items,row),items)
        self.assertIsNone(items[-1]["think_tok"])
        self.assertEqual(items[1]["think_tok"],0)
        items[1]["out_tok"]=7
        self.assertRaises(Exception,readout.check_samples,items,row)

    def test_T09_T10_direct_grant_receipts_and_margins(self):
        base=Path(self.tmp.name)
        folder=base/"period-08"
        folder.mkdir(mode=0o700)
        def receipt(name,**obj):
            path=folder/name
            path.write_text(json.dumps(obj))
            path.chmod(0o600)
        receipt("begin-01",start=50,session=dict(requests_left=20))
        receipt("call-001",at=55,round=1)
        receipt("call-002",at=160,round=1)
        s=dict(active=True,real=True,closed=None,issue=None,pending=True,start=41,until=1200,
               rest_seconds=300,completed=0,previous=8,requests=20,reserved=2,limit=6,attempted=1,
               priority=True,direct=True,private_dm=dict(received=0,polls=2,interval_s=2,
                   last=dict(decision="no-new-message",finished=143,body="hidden")))
        work=readout.live_work(base,s,8)
        self.assertEqual(work,dict(start=50,times=[55,160],kind="wake"))
        data=readout.build(s,780,work,{})
        self.assertTrue(data["between"])
        self.assertFalse(readout.build(s,781,work,{})["between"])
        self.assertFalse(readout.build(dict(s,reserved=14),300,work,{})["between"])
        self.assertEqual(data["poll_result"],"no-new-message")
        self.assertNotIn("hidden",str(data))
        s.update(pending=False)
        self.assertEqual(readout.build(s,770,None,{})["status"],"listening")
        self.assertEqual(readout.build(s,890,None,{})["status"],"ending")
        receipt("call-002",at=160,round=2)
        self.assertRaises(Exception,readout.live_work,base,s,8)

    def test_T09_T12_projection_interruption_and_resumption_do_not_reset_grant(self):
        base=Path(self.tmp.name)
        folder=base/"period-08"/"resume-01"
        folder.mkdir(mode=0o700,parents=True)
        s=dict(active=False,real=True,closed=dict(reason="interrupted",ended=150),
               issue=dict(controller=dict(category="missing_receipt",detail="not exposed")),
               pending=True,start=41,until=1800,rest_seconds=300,completed=0,previous=8,
               requests=20,reserved=4,limit=6,attempted=1,priority=True,direct=True,
               private_dm=dict(received=0,polls=3,interval_s=2))
        review=readout.build(s,155,None,{})
        self.assertEqual(review["status"],"review")
        self.assertEqual(review["interrupted"],"missing_receipt")
        self.assertNotIn("not exposed",json.dumps(review))
        s.update(active=True,pending=False,issue=None,closed=None,resumptions=1,
                 abandoned=4,discarded_end=150)
        rest=readout.build(s,180,None,{})
        self.assertEqual((rest["status"],rest["due"],rest["lost"]),("rest",450,4))
        for name,obj in (("begin-01",dict(start=451,session=dict(requests_left=16))),
                         ("call-005",dict(at=454,round=1)),("call-006",dict(at=537,round=1))):
            path=folder/name
            path.write_text(json.dumps(obj))
            path.chmod(0o600)
        s.update(pending=True,reserved=6,attempted=2)
        data=readout.build(s,560,readout.live_work(base,s,8),{})
        self.assertEqual((data["status"],data["until"],data["reserved"],data["lost"]),
                         ("wake",1800,6,4))
        self.assertEqual(data["work"],dict(start=451,times=[454,537],kind="wake"))
        self.assertFalse(readout.build(s,1800,data["work"],{})["active"])

    def test_T08_T12_inline_visibility_and_idle_not_total_time(self):
        event=dict(index=1,calls=2,presented=True,decision="delivered",body="hidden",
                   queue_ms=10,compose_ms=20,delivery_ms=30)
        row=dict(checkpoint=4,start=1,finished=500,calls=4,in_tok=1,out_tok=1,round=2,
                 complete=True,web=0,web_ok=0,bad_exits=0,inline=[event],
                 activities=dict.fromkeys(("action","thought","idle","observation","shell-output",
                                           "h01.request","final"),0),
                 boundary=dict(reason="voluntary_final",max_output=10000,worker_seconds=300,
                     window_ms=900000,progress_events=100,elapsed_ms=360000,quiet_ms=1000))
        card=readout.activity(row,{})
        self.assertTrue(card["idle_clock"] and card["embedded"][0]["presented"])
        self.assertEqual((card["signals_seen"],card["elapsed_ms"],card["quiet_ms"]),(100,360000,1000))
        self.assertEqual(card["embedded"][0]["result"],"delivered")
        self.assertNotIn("hidden",str(card))
        for why in ("provider_idle_timeout","provider_window_deadline","window_margin","operator_pause"):
            row["boundary"]["reason"]=why
            self.assertEqual(readout.activity(row,{} )["result"],why)
