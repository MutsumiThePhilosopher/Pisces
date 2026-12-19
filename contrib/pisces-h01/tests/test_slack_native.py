"""One sealed DM, a distinct note grant and the original native Slack outbound.

All external transport is off. No operator or personal data in test output.
"""
from pathlib import Path
import json
import os
import subprocess
import tempfile
import unittest
import uuid

from native import BASE
from pisces_h01 import native_model, public_read
from pisces_h01.codec import Rejected, canonical, key
from pisces_h01.config import write_private
from sandbox import slack_api as api, slack_gate as gate, slack_pair as pair, slack_native as native
from sandbox import night_review, vault
from test_slack_pair import FakeWeb, OWNER, BINDING, synthetic


class Operator(unittest.TestCase):
    def test_T02_T11_T12_exclusive_cursor_reserve_once_check_before_emission(self):
        now=[1764020210.]
        client=FakeWeb()
        with tempfile.TemporaryDirectory() as temp:
            store=pair.Store(Path(temp)/"op",rpc=client,clock=lambda:now[0])
            with store.locked(creating=True):
                write_private(store.owner,canonical(OWNER).encode())
                write_private(store.creds,canonical(dict(token=synthetic(),binding=BINDING,
                                                          after="1764020005.000000")).encode())
                raw=dict(user=OWNER["user"],type="message",text="hello",ts="1764020200.000123")
                client.items.append(raw)
                def exchange(label="identity"):
                    return gate.Exchange(store,label,lambda:None,real=False)
                e=exchange()
                g,text=e.begin("reply")
                self.assertEqual(text,"hello")
                self.assertNotIn(OWNER["user"],canonical(g))
                self.assertNotIn(BINDING["channel"],canonical(g))
                self.assertEqual(g["instance"],api.exchange_id(BINDING,raw["ts"]))
                def post(obj,body="Hi there."):
                    return dict(instance=obj.grant["instance"],out=str(uuid.uuid4()),
                                incoming=str(uuid.uuid4()) if obj.grant["kind"]=="reply" else None,body=body)
                packet=post(e)
                for modified in (dict(channel="D01OTHERAB"),dict(out="bad"),dict(body=synthetic()),
                                  dict(instance=str(uuid.uuid4()))):
                    with self.assertRaises(Rejected):
                        gate.envelope(dict(packet,**modified),g)
                self.assertEqual(e.submit(packet),"simulated")
                self.assertTrue((store.root/("reserved-"+key("slack.out",g["instance"]))).is_file())
                self.assertEqual(store.status()["attempts"]["simulated"],1)
                self.assertEqual(store.status()["attempts"]["delivered"],0)
                with self.assertRaisesRegex(Rejected,"already_reserved"):
                    e.submit(packet)
                with self.assertRaisesRegex(Rejected,"cooldown"):
                    exchange().begin("reply")
                with self.assertRaisesRegex(Rejected,"different_identity"):
                    exchange("other").begin("reply")
                now[0]+=65
                self.assertIsNone(exchange().begin("reply"))
                test=exchange()
                test.begin("note")
                self.assertEqual(test.submit(post(test)),"skipped")  # repeated within 300s
                now[0]+=65
                client.items.append(dict(raw,ts=f"{int(now[0])-1}.567891"))
                current=exchange()
                current.begin("reply")
                store.disable()
                self.assertEqual(current.submit(post(current,"Different answer")),"skipped")
                self.assertFalse(any(m=="chat.postMessage" for m,d in client.calls))
                store.enable()
                now[0]+=65
                self.assertIsNone(exchange().begin("reply"))  # revoked grant is still spent
                now[0]+=65
                client.items.append(dict(raw,ts=f"{int(now[0])-1}.445600"))
                changed=exchange()
                changed.begin("reply")
                client.room.update(user="U010OTHER")
                self.assertEqual(changed.submit(post(changed,"No rerouting")),"skipped")
                self.assertFalse(any(m=="chat.postMessage" for m,d in client.calls))

    def test_T12_gate_never_accepts_a_new_target_or_delegated_permission(self):
        to=gate.address(os.urandom(32),BINDING)
        grant=dict(instance=str(uuid.uuid4()),kind="reply",address=to,real=False)
        parent=str(uuid.uuid4())
        row=dict(type="message",source="chat",to=to,reply_to=parent,step_id=str(uuid.uuid4()),
                 content="Hello",**{"from":"pisces"})
        native.check_reply(row,grant,parent)
        for changes in ({"from":"somebody"},dict(source="monolith"),dict(to="slack-CCC"),
                        dict(reply_to=str(uuid.uuid4())),dict(follow_up=True),dict(reaction="ok"),
                        dict(content_b64=""),dict(key="sender"),dict(filename="ignored"),dict(thread_ts="0")):
            with self.assertRaises(Rejected):
                native.check_reply(dict(row,**changes),grant,parent)
        for changes in (dict(address="slack-U123-D123"),dict(kind="any"),dict(real=True),
                        dict(instance="new"),dict(contact=True)):
            with self.assertRaises(Rejected):
                gate.ticket(dict(grant,**changes),False)
        for changed in ("**unexpected change**","chat reply unsafe hi","<@U00TEST01>","x"*47):
            with self.assertRaises(Rejected):
                native.verified_body(changed)

    def test_T11_provider_fds_do_not_escape_after_relay_close(self):
        from types import SimpleNamespace
        from pisces_h01.config import policy
        n=SimpleNamespace(name="pisces",env={},lab_fds=(405,))
        control=SimpleNamespace(cfg=policy({}))
        with native_model.Relay(n,control,native_model.SIMULATED,public_reads=1):
            self.assertIn(native_model.KEY,n.env)
            self.assertIn(public_read.KEY,n.env)
            retained=n.lab_fds[1:]
        self.assertEqual(n.env,{})
        self.assertEqual(n.lab_fds,(405,))
        for fd in retained:
            with self.assertRaises(OSError):
                os.fstat(fd)

    def test_T08_T10_T11_T12_upstream_operator_dm_then_separate_optional_note(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"closed"
            def cli(*args,body=None,expected=0):
                p=subprocess.run([BASE/"deploy"/args[0],*args[1:]],input=body,
                                 timeout=120,capture_output=True)
                self.assertEqual(p.returncode,expected,(p.stdout[-180:],p.stderr[-180:]))
                return p.stdout
            cli("pisces-night","--offline",root,"--once",body=b"Independent test material.")
            original=next((root/"checkpoints/v1/ids/pisces").glob("trajectories/*/trajectory.jsonl"))
            first=original.read_bytes()
            cli("pisces-slack","--offline-note",root,expected=2)
            cli("pisces-slack","--allow-one-reply",root,expected=2)
            with vault.locked(str(root),native_model.SIMULATED):
                cli("pisces-slack","--offline-reply",root,expected=2)
            receipts=[]
            for kind in ("reply","note"):
                raw=cli("pisces-slack","--offline-"+kind,root)
                self.assertNotIn(b"slack-U",raw)
                self.assertNotIn(b"synthetic",raw)
                result=json.loads(raw)
                self.assertTrue(result["verified"] and result["simulated"])
                self.assertFalse(result["sent_external"])
                self.assertEqual((result["decision"],result["submitted"]),("simulated",0))
                receipts.append(result)
            mid=next((root/"checkpoints/v2/ids/pisces").glob("trajectories/*/trajectory.jsonl"))
            reaction=[json.loads(line) for line in mid.read_bytes()[len(first):].splitlines()]
            self.assertEqual(sum(s["type"]=="shellm-run" for s in reaction),1)
            self.assertEqual(sum(s["type"]=="final" for s in reaction),1)
            self.assertFalse(any(s["type"]=="error" for s in reaction))
            self.assertEqual(original.read_bytes(),first)
            final=next((root/"checkpoints/v3/ids/pisces").glob("trajectories/*/trajectory.jsonl"))
            stored=final.read_bytes()
            self.assertTrue(stored.startswith(first))
            changes=[json.loads(line) for line in stored[len(first):].splitlines()]
            messages=[s for s in changes if s["type"]=="message"]
            notices=[s for s in changes if s["type"]=="delivery"]
            # In the real native flow the DM exit reaches the operator before
            # the post-response Monolith FINAL and its checkpoint.
            self.assertLess(changes.index(notices[0]),
                            next(i for i,s in enumerate(changes) if s["type"]=="final"))
            grants=[s["payload"]["contact"] for s in changes if s.get("kind")=="h01.authority.changed"]
            self.assertEqual(grants,[True,False,True,False])
            self.assertEqual(len(messages),3)
            self.assertTrue(messages[0]["from"].startswith("slack-U"))
            self.assertEqual(messages[0]["step_id"],messages[1]["reply_to"])
            self.assertNotIn("reply_to",messages[2])
            self.assertEqual([s["to"] for s in messages[1:]],[messages[0]["from"]]*2)
            self.assertEqual([s["trigger_step"] for s in notices],[m["step_id"] for m in messages[1:]])
            self.assertTrue(all(m["source"]=="chat" for m in messages))
            self.assertTrue(all(s["status"]=="skipped" and s["reason"]=="simulated" and
                                s["source"]=="slack-bridge" for s in notices))
            self.assertEqual(len([s for s in changes if s["type"]=="slack-draft"]),1)
            original_review=cli("pisces-review","--verify",root)
            check=json.loads(original_review)["reconciled"]
            self.assertEqual([check["slack_"+k] for k in ("exchanges","received","delivered","simulated")],
                             [2,1,0,2])
            self.assertEqual(cli("pisces-review","--verify",root),original_review)
            metrics=json.loads(cli("pisces-review","--metrics",root))
            self.assertTrue(metrics["verified"])
            self.assertFalse(metrics["real"])
            init,dm,note=metrics["rows"]
            self.assertEqual([v["kind"] for v in metrics["rows"]],["completed","dialog","follow"])
            self.assertEqual(set(init["native"]["efforts"]),{"max"})
            self.assertEqual(set(dm["auxiliary"]["efforts"]),{"high"})
            for group in [init["native"],dm["native"],dm["auxiliary"],note["native"]]:
                self.assertGreater(group["request_ms"],0)
                self.assertEqual(group["think_tok"],0)
                self.assertEqual(group["out_tok"],7*group["calls"])
            self.assertTrue(dm["latency"]["before_final"])
            self.assertIsNone(dm["latency"]["ack_ms"])
            self.assertIsNone(note["latency"])
            timing=json.loads(cli("pisces-review","--latency",root))
            self.assertEqual(timing["rows"],[dict(checkpoint=2,**dm["latency"])])
            self.assertGreaterEqual(timing["rows"][0]["reply_ms"],0)
            self.assertEqual(timing["rows"][0]["result"],"simulated")
            for phrase in ("Independent test","slack-U","synthetic","Local receipt.","/tmp/"):
                self.assertNotIn(phrase,canonical(metrics))
            self.assertEqual(final.read_bytes(),stored)
            # Inspect a modified in-memory view only, leaving history untouched.
            rows=[json.loads(x) for x in stored.splitlines()]
            last=next(i for i,x in enumerate(rows) if x.get("kind")=="h01.library.offered"
                      and x["payload"]["edition"]==3)
            from collections import Counter
            events=rows[last:]
            target=next(x for x in events if x["type"]=="delivery")
            target["status"]="delivered"
            with self.assertRaises(Rejected):
                night_review.check_exchange(events,dict(slack="simulated",real=False,state="follow"),Counter())
            cli("pisces-night","--stop",root)
            cli("pisces-slack","--offline-reply",root,expected=2)
            self.assertEqual(final.read_bytes(),stored)
            if os.getenv("H01_EVIDENCE"):
                path=Path(os.environ["H01_EVIDENCE"])/"slack-chain.json"
                path.write_text(canonical(dict(receipts=receipts,contact=grants,
                    notices=[s["status"] for s in notices],counts={k:v for k,v in check.items()
                             if k.startswith("slack_")},replay_unchanged=True,denied_after_stop=True))+"\n")
