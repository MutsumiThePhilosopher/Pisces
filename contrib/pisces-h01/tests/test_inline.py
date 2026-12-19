"""One actual shellm run, ordinary subscriber, synthetic operator transport only."""
import json
from pathlib import Path
import os
import runpy
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from native import BASE
from pisces_h01 import codex_rpc,limits,native_model
from pisces_h01.codec import Rejected,canonical,hashed
from sandbox import connected,focus,inline,interval,night_review,slack_operator,vault


class Interleave(unittest.TestCase):
    def test_T02_T08_T09_T10_T11_same_run_visible_before_next_model(self):
        app=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
        initial=app["turn"]
        wake=runpy.run_path(str(BASE/"deploy/pisces-wake"))["wake"]
        def code(path):
            return app if Path(path).name=="chatgpt-session" else runpy.run_path(str(path))
        start=slack_operator.Rehearsal.begin
        calls=[]
        capture=[]
        incoming=[]
        claim=[]
        def after_first(transport,*a,**kw):
            if not calls:
                return None
            self.assertFalse(incoming)
            grant,text=start(transport,*a,**kw)
            msg=text+" Here is inert syntax: $(false) and a quoted \"line\"."
            incoming.append(msg)
            return grant,msg
        def observe(auth,options,prompt):
            self.assertIsNone(auth)
            role=native_model.task_hint(prompt)
            effort=options["requested_effort"]
            calls.append((role,effort,prompt))
            shared=options.get("shared",False)
            left=options.get("wake_turns",0)
            extra=codex_rpc.wake_instructions(left,shared=shared)
            system,history=codex_rpc.render(prompt,extra,shared=shared)
            wire=dict(baseInstructions=system,input=[dict(type="text",text=history)],
                      outputSchema=codex_rpc.TEXT_SCHEMA,model=native_model.SIMULATED,effort=effort)
            result=initial(auth,options,prompt)
            self.assertEqual(options["effort"],effort)
            capture.append(dict(role=role,shared=shared,blocks=left,worker_seconds=options["worker_seconds"],
                                max_output=prompt["max_output"],prompt_sha256=hashed(prompt),
                                wire=wire,sha256=hashed(wire)))
            return result
        submit=slack_operator.Rehearsal.submit
        def deliver(transport,obj):
            claim.append(len(calls))
            return submit(transport,obj)
        with tempfile.TemporaryDirectory() as tmp:
            slot=str(Path(tmp)/"mobile")
            subprocess.run([BASE/"deploy/pisces-night","--offline",slot,"--once"],input=b"A quiet beach.",
                           capture_output=True,timeout=120,check=True)
            policy=canonical(dict(previous=1,until=int(time.time())+1800,
                                  shared_timeout=300,shared_max_output=10000)).encode()
            check=connected.start(slot,False,None,None,check=True,window_raw=policy)
            self.assertFalse(check["started"] or check["slack_checked"])
            self.assertEqual(check["previous"],1)
            with patch.object(slack_operator.Rehearsal,"begin",after_first), \
                    patch.object(slack_operator.Rehearsal,"submit",deliver), \
                    patch.dict(wake.__globals__,runpy=SimpleNamespace(run_path=code)), \
                    patch.dict(app["launch"].__globals__,turn=observe):
                state=connected.start(slot,False,wake,lambda _:None,window_raw=policy)
            self.assertFalse(state["issue"],(state["issue"],[r for r,_,_ in calls],claim))
            self.assertEqual([r for r,_,_ in calls],["monolith","responder","notes","monolith"])
            self.assertEqual([e for _,e,_ in calls],["max","high","high","max"])
            self.assertEqual(claim,[2]) # simulated Slack before notes or FINAL
            self.assertEqual(len(incoming),1)
            msg=incoming[0]
            history=calls[-1][2]["messages"]
            self.assertNotIn(msg,canonical(calls[0][2]))
            self.assertIn(msg,calls[1][2]["messages"][-1]["content"])
            self.assertIn(canonical(msg),history[-1]["content"])
            self.assertIn("private_draft",history[-1]["content"])
            self.assertIn("No second reply",history[-1]["content"])
            self.assertEqual((state["reserved"],state["totals"]["calls"],state["completed"]),(4,4,1))
            self.assertFalse(state["sent_external"] or state["active"] or state["pending"])
            dm=state["private_dm"]
            self.assertEqual((dm["received"],dm["simulated"],dm["presented"],dm["inline"],dm["calls"]),(1,1,1,1,2))
            self.assertEqual(state["last"]["checkpoint"],2)
            self.assertTrue(state["last"]["complete"])
            self.assertEqual(state["last"]["activities"]["final"],1)
            self.assertEqual(state["last"]["activities"]["delivery"],1)
            base,_=vault.layout(slot)
            self.assertEqual(vault.generation(base/"checkpoints"),2)
            timeline=focus.status(slot,detailed=True)
            self.assertEqual(timeline["dialogs"],[])
            self.assertIn("同一轮",focus.brief(timeline))
            summary=night_review.review(slot,True,measured=True)
            self.assertEqual(summary["reconciled"]["slack_simulated"],1)
            self.assertEqual(summary["reconciled"]["slack_received"],1)
            self.assertTrue(summary["verified"])
            last=summary["reconciled"]["measurements"][-1]
            self.assertEqual(last["native"]["efforts"],["max"]*2)
            self.assertEqual(last["auxiliary"]["efforts"],["high"]*2)
            self.assertEqual(last["inline"],state["last"]["inline"])
            latency=json.loads(subprocess.check_output([BASE/"deploy/pisces-review","--latency",slot],
                                                       timeout=80))
            self.assertTrue(latency["rows"][0]["presented"])
            self.assertEqual(latency["rows"][0]["result"],"simulated")
            self.assertIsNone(latency["rows"][0]["ack_ms"])
            self.assertNotIn(msg,canonical(timeline))
            self.assertNotIn(msg,canonical(summary))
            self.assertEqual(night_review.review(slot,True,measured=True),summary)
            self.assertEqual([c["shared"] for c in capture],[True,False,False,True])
            self.assertEqual([c["blocks"] for c in capture],[180,0,0,177])
            self.assertEqual([c["worker_seconds"] for c in capture],[300,63,63,300])
            self.assertEqual([c["max_output"] for c in capture[::3]],[10000,10000])
            self.assertTrue(all(c["max_output"]<=2048 for c in capture[1:3]))
            if "H01_EVIDENCE" in os.environ:
                data=dict(simulated=True,sent_external=False,requests=capture,message=msg,
                          simulated_delivery_after=claim,exchanges=state["last"]["inline"],
                          verified=summary["verified"],format=1)
                out=Path(os.environ["H01_EVIDENCE"])/"inline-requests.json"
                out.write_text(canonical(data)+"\n")
            with self.assertRaises(Rejected):
                connected.start(slot,False,None,None,check=True,window_raw=policy)
            row=interval.read(base,"follow-02.json")
            row["inline"][0]["presented"]=False
            (base/"follow-02.json").write_text(canonical(row))
            with self.assertRaises(Rejected):
                focus.status(slot)
            with self.assertRaises(Rejected):
                night_review.review(slot,True)

    def test_T02_T08_T10_T11_two_ordered_injections_one_decline_and_replay(self):
        from test_slack_pair import FakeWeb,OWNER,BINDING,synthetic
        from pisces_h01.config import write_private
        from sandbox import slack_pair,slack_gate
        from secrets import token_hex
        app=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
        initial=app["turn"]
        wake=runpy.run_path(str(BASE/"deploy/pisces-wake"))["wake"]
        def code(p):
            return app if Path(p).name=="chatgpt-session" else runpy.run_path(str(p))
        stamp=[1764020010.]
        now=lambda:stamp[0]
        client=FakeWeb()
        first="No acknowledgement needed for "+token_hex(4)+"."
        second="Where did the previous observation lead "+token_hex(4)+"?"
        visible=[]
        calls=[]
        with tempfile.TemporaryDirectory() as tmp:
            slot=str(Path(tmp)/"shared")
            subprocess.run([BASE/"deploy/pisces-night","--offline",slot,"--once"],
                           input=b"Rain on the window.",capture_output=True,timeout=120,check=True)
            store=slack_pair.Store(Path(tmp)/"chat",rpc=client,clock=now)
            with store.locked(creating=True):
                write_private(store.owner,canonical(OWNER).encode())
                write_private(store.creds,canonical(dict(token=synthetic(),binding=BINDING,
                                                      after="1764020005.000000")).encode())
            def fixture(channel):
                guard=channel.stack.enter_context(store.locked())
                return slack_gate.Exchange(guard,channel.period.info["instance"],channel.permitted,
                                             real=False,elapsed=now)
            def scripted(auth,options,prompt):
                self.assertIsNone(auth)
                role=native_model.task_hint(prompt)
                calls.append(role)
                stamp[0]+=6
                if role=="monolith":
                    self.assertEqual(options["requested_effort"],"max")
                    raw=prompt["messages"][-1]["content"]
                    visible.append((first in raw,second in raw))
                    if len(visible)==1:
                        raw=dict(user=OWNER["user"],type="message")
                        client.items.extend([dict(raw,text=second,ts="1764020014.111111"),
                                dict(raw,text="Unpaired message",user="U99OTHERAA",ts="1764020011.111111"),
                                dict(raw,text=first,ts="1764020012.111111")])
                        cmd="printf '%s' 'First observation.'"
                    elif len(visible)==2:
                        self.assertIn("First observation.",raw)
                        self.assertIn('"responder":"no-reply"',raw)
                        cmd="printf '%s' 'Another finding.'"
                    else:
                        self.assertIn("Another finding.",raw)
                        self.assertIn('"responder":"simulated"',raw)
                        cmd="FINAL='Leaving these observations for later.'"
                    body=chr(96)*3+"bash\n"+cmd+"\n"+chr(96)*3
                elif role=="responder" and first in prompt["messages"][-1]["content"]:
                    self.assertEqual(options["requested_effort"],"high")
                    body="NO_REPLY"
                else:
                    return initial(auth,options,prompt)
                options["effort"]=options["requested_effort"]
                return 0,dict(response=body,usage=dict(in_tok=100,out_tok=33,think_tok=7))
            with vault.locked(slot,native_model.SIMULATED) as (base,info):
                p=connected.Connected(slot,base,info,real=False,clock=now,elapsed=now,
                                      priority=True,fresh=True)
                p.poll_due=now()+2
                with patch.object(inline.Channel,"acquire",fixture), \
                        patch.dict(wake.__globals__,runpy=SimpleNamespace(run_path=code)), \
                        patch.dict(app["launch"].__globals__,turn=scripted):
                    result=p.run_joined(wake,emit=lambda _:None,offline_rounds=1)
                self.assertFalse(result["issue"],(result["issue"],calls))
                self.assertEqual(visible,[(False,False),(True,False),(False,True)])
                self.assertEqual(calls,["monolith","responder","monolith","responder","notes","monolith"])
                dm=result["private_dm"]
                self.assertEqual((dm["inline"],dm["presented"],dm["no-reply"],dm["simulated"]),(2,2,1,1))
                self.assertEqual(result["last"]["activities"]["message"],3)
                self.assertEqual(result["last"]["activities"]["delivery"],1)
                self.assertEqual(result["reserved"],6)
                self.assertTrue(result["last"]["complete"])
                summary=night_review.review(slot,True,measured=True)
                self.assertEqual(summary["reconciled"]["slack_silent"],1)
                self.assertEqual(summary["reconciled"]["slack_received"],2)
                self.assertTrue(summary["verified"])
                self.assertEqual(vault.generation(base/"checkpoints"),2)
                self.assertEqual([e["index"] for e in result["last"]["inline"]],[1,3])
                self.assertTrue(all(e["queue_ms"] is not None for e in result["last"]["inline"]))
                with store.locked():
                    stamp[0]+=5
                    again=slack_gate.Exchange(store,info["instance"],lambda:None,real=False,elapsed=now)
                    self.assertIsNone(again.begin("reply",period_start=p.started,inbox=p.inbox,before_claim=lambda:None))
                    self.assertEqual(store.status()["attempts"]["simulated"],1)
                self.assertFalse(any(m=="chat.postMessage" for m,_ in client.calls))
                if "H01_EVIDENCE" in os.environ:
                    data=dict(synthetic=True,external=False,call_order=calls,run_count=1,after_each_call=visible,
                              exchanges=result["last"]["inline"],activities=result["last"]["activities"],
                              replay_verified=summary["verified"],metering=summary["reconciled"]["measurements"][-1])
                    (Path(os.environ["H01_EVIDENCE"])/"inline.json").write_text(canonical(data)+"\n")

    def test_T02_T09_T11_response_or_note_outage_never_retries_or_loses_prior_work(self):
        from pisces_h01.codec import Fault
        app=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
        initial=app["turn"]
        wake=runpy.run_path(str(BASE/"deploy/pisces-wake"))["wake"]
        def code(p):
            return app if Path(p).name=="chatgpt-session" else runpy.run_path(str(p))
        for at in ("responder","notes"):
            with self.subTest(at=at), tempfile.TemporaryDirectory() as tmp:
                slot=str(Path(tmp)/"break")
                subprocess.run([BASE/"deploy/pisces-night","--offline",slot,"--once"],
                               input=b"A wind vane.",capture_output=True,timeout=120,check=True)
                calls=[]
                stamp=[1764020030.]
                clock=lambda:stamp[0]
                def unavailable(auth,options,prompt):
                    role=native_model.task_hint(prompt)
                    calls.append(role)
                    stamp[0]+=5
                    if role==at:
                        raise Fault("provider_network")
                    return initial(auth,options,prompt)
                with vault.locked(slot,native_model.SIMULATED) as (base,info):
                    p=connected.Connected(slot,base,info,real=False,priority=True,fresh=True,
                                          clock=clock,elapsed=clock)
                    p.poll_due=clock()+1
                    with patch.dict(wake.__globals__,runpy=SimpleNamespace(run_path=code)), \
                            patch.dict(app["launch"].__globals__,turn=unavailable):
                        state=p.run_joined(wake,emit=lambda _:None,offline_rounds=1)
                    self.assertEqual(calls,["monolith","responder"]+(["notes"] if at=="notes" else []))
                    self.assertFalse(state["issue"] or state["pending"],state["issue"])
                    self.assertEqual(state["closed"]["reason"],"incomplete")
                    self.assertFalse(state["sent_external"] or state["active"])
                    self.assertEqual(state["reserved"],len(calls))
                    self.assertEqual(state["totals"]["unmetered"],1)
                    last=state["last"]
                    self.assertFalse(last["complete"])
                    self.assertEqual(last["boundary"]["reason"],"provider_network")
                    self.assertEqual(last["activities"]["shell-output"],1)
                    self.assertEqual(last["activities"]["final"],0)
                    self.assertEqual(last["activities"]["delivery"],int(at=="notes"))
                    dm=state["private_dm"]
                    self.assertEqual(dm["presented"],0)
                    self.assertEqual(dm["simulated"],int(at=="notes"))
                    self.assertEqual(dm["reply-failed"],int(at=="responder"))
                    self.assertEqual(dm["no-reply"],0)
                    verified=night_review.review(slot,True,measured=True)
                    self.assertTrue(verified["verified"])
                    self.assertEqual(verified["reconciled"]["slack_reply_failed"],int(at=="responder"))
                    self.assertEqual(vault.generation(base/"checkpoints"),2)

    def test_T09_T11_T12_capacity_pause_and_immutable_receipts(self):
        from sandbox import slack_gate
        with tempfile.TemporaryDirectory() as tmp:
            mark=Path(tmp)/"incomplete"
            mark.touch()
            p=SimpleNamespace(inbox=slack_gate.Inbox(),active=True,base=Path(tmp),index=1,completed=0,
                              used=1,prior=0,requests=7,cause=lambda:"",left=lambda:500,elapsed=lambda:10,
                              poll_due=0)
            gate=inline.Channel(p)
            with patch.object(gate,"acquire",side_effect=AssertionError("premature claim")):
                self.assertIsNone(gate.poll(1))  # only six remaining, no room for continuation
                p.requests=8
                p.left=lambda:359
                self.assertIsNone(gate.poll(1))
                p.left=lambda:500
                p.cause=lambda:"operator_pause"
                with self.assertRaises(Rejected):
                    gate.poll(1)
                p.cause=lambda:""
                mark.unlink()
                with self.assertRaises(Rejected):
                    gate.poll(1)
            row=dict(index=1,calls=1,decision="no-reply",queue_ms=0,delivery_ms=None,compose_ms=None,
                     presented=True)
            inline.validate([row],False,3)
            for altered in (dict(decision="delivered"),dict(index=0),dict(presented=False),dict(queue_ms=-2),
                            dict(calls=7),dict(delivery_ms=0),dict(hidden="ignored")):
                with self.assertRaises(Rejected):
                    inline.validate([dict(row,**altered)],False,3)
            with self.assertRaises(Rejected):
                inline.validate([row,row],False,5)
            gate.expected="missing"
            with self.assertRaises(Rejected):
                gate.present({"prompt":{"system":"not the native system","messages":[]}})
