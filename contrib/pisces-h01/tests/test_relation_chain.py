"""A real digital utterance, withdrawn preference, linked past, local query and follow-up measurement."""
from __future__ import annotations

import hashlib
import json
import random
import tempfile
import unittest

from choices import data as delivered
from native import Native
from pisces_h01 import attention, experience
from pisces_h01.cli import expand
from pisces_h01.codec import Rejected
from pisces_h01.runtime import describe, replay, session
from pisces_h01.store import rows, state_digest
from test_dispatch import prepare, save
from test_prediction import file, forecast, item, result


def incoming(n, name, text):
    n.call("chat", "send", "--from", name, "--to", n.name, data=text)
    return n.rows("message")[-1]["step_id"]


class Interpersonal(unittest.TestCase):
    def pair(self, arm, n, seed):
        rng=random.Random(seed)
        handle, old, new = ["item"+format(rng.getrandbits(34),"x") for _ in range(3)]
        account=experience.account_id("local",handle)
        c=prepare(n,"relation-step",calls=6,context_max_candidates=12,context_token_budget=3400,
                  background=arm!="no_background",error_candidates=arm!="no_error")
        area=n.work/c.cfg["probe_dir"]
        area.mkdir()
        (area/old).write_bytes(b"field report")
        one=incoming(n,handle,"My preferred local edition is "+old+".")
        with session(c) as r:
            receipt=r.attest(one,"local",handle)
            explicit=r.statement(dict(message=one,kind="preference",value=old))
            past=r.propose("episode",dict(steps=[one],topics=["shared local edition"]))
            first=r.probe(old)
            pid=forecast(r,file(old),prob=.9,horizon=60000)
        (area/old).rename(area/new)
        statement="I withdraw that choice. I prefer "+new+". Do not contact me."
        two=incoming(n,handle,statement)
        with session(c) as r:
            new_receipt=r.attest(two,"local",handle)
            withdrawal=r.statement(dict(message=two,kind="withdraw",withdraw=explicit))
            change=dict(message=two,kind="preference",value=new)
            active=r.propose("relation",change) if arm=="hypothesis" else r.statement(change)
            grant=r.authority(dict(account=account,contact=False,visible=True,reason="no contact"))
            observed=r.probe(old)
            mismatch=result(r,pid)
            self.assertEqual((mismatch["status"],mismatch["evidence"],mismatch["brier"]),
                             ("contradicted",[observed],.81))
            view=experience.relations(r.db,account)
            self.assertEqual(view["shared_episodes"],[past])
            self.assertFalse(view["contact"] or view["external_delivery"])
            self.assertEqual([x["step"] for x in view["messages"]],[one,two])
            entries={x["id"]:x for x in view["entries"]}
            self.assertEqual([x["id"] for x in view["entries"] if x["active"]],[active])
            self.assertEqual(entries[explicit]["withdrawn_by"],withdrawal)
            self.assertEqual(entries[active]["source"],"hypothesis" if arm=="hypothesis" else "explicit_statement")
        signal="The local edition changed."
        n.append("observation",source="lab",content=signal)
        n.call("thinkers","step","monolith")
        reqs=n.requests()
        self.assertEqual(len(reqs),2 if arm=="explicit" else 1)
        body="\n".join(m["content"] for m in reqs[0]["messages"])
        self.assertIn(signal,body)
        raw,=n.rows("prompt")
        self.assertIn(raw["content"].strip(),body)
        block=delivered(body)
        selection=expand(block["selection"])
        items=block["candidates"]
        rel=[q for q in items if q["kind"]=="relation"]
        self.assertEqual([expand(q["target"]) for q in rel],[] if arm=="no_background" else [active])
        if rel:
            self.assertEqual(rel[0]["data"]["source"],entries[active]["source"])
            self.assertFalse(rel[0]["data"]["grants_permission"])
            self.assertIn(two,[expand(x) for x in rel[0]["refs"]])
        self.assertEqual(any(q["kind"]=="prediction_error" for q in items),arm!="no_error")
        outputs=n.rows("shell-output")
        self.assertEqual(len(outputs),len(reqs))
        for output in outputs:
            self.assertEqual(output["exit"],0,output["stderr"][-150:])
        self.assertFalse(n.rows("delivery") or n.rows("error"))
        self.assertEqual([m["step_id"] for m in n.rows("message")],[one,two])
        proof=dict(arm=arm,seed=seed,signal=signal,text=statement,account=account,old=old,new=new,
                   utterances=[one,two],attestations=[receipt,new_receipt],episode=past,prior=explicit,
                   withdrawn=withdrawal,current=active,source=entries[active]["source"],authority=grant,
                   first=first,prediction=pid,measurement=observed,outcome=mismatch,rendered=block,
                   run=raw["run_id"],prompt=raw["step_id"],selection=selection,
                   commands=[q["answer"] for q in reqs],exits=[o["exit"] for o in outputs],
                   shell=[o["step_id"] for o in outputs],delivery=False)
        with session(c) as r:
            r.drain()
            self.assertFalse(describe(r.db)["faults"])
            presented=attention.inspect(r.db,selection)
            self.assertEqual(presented["prompt"],raw["step_id"])
            proof.update(block_hash=presented["block_hash"],receipt=presented["receipt"])
            other=rows(r.db,"SELECT id FROM predictions WHERE id!=?",(pid,))
            if arm=="explicit":
                self.assertIn("relation query",reqs[0]["answer"])
                feedback=outputs[0]["stdout"].strip()
                self.assertIn(feedback,reqs[1]["messages"][-1]["content"])
                self.assertIn("predict register",reqs[1]["answer"])
                self.assertEqual(json.loads(feedback),dict(contact=0,external_delivery=False,
                    shared_episodes=[past],active=[dict(id=active,value=new)]))
                self.assertEqual(presented["responses"][0]["decision"],"attempt")
                q,=other
                after=result(r,q["id"])
                self.assertEqual((after["status"],after["brier"]),("verified",.0625))
                record,=rows(r.db,"SELECT * FROM observations WHERE id=?",(after["evidence"][0],))
                self.assertGreaterEqual(record["occurred"],item(r,q["id"])["start"])
                self.assertEqual(record["object"],new)
                reading=json.loads(record["detail"])
                self.assertEqual(reading["sha256"],hashlib.sha256((area/new).read_bytes()).hexdigest())
                self.assertEqual(len(n.rows("action")),1)
                proof.update(readback=feedback,followup=q["id"],outcome2=after,reading=reading)
                for j,request in enumerate(reqs):
                    save("t10-relation-request-"+str(j+1)+".json",request,n)
            else:
                self.assertEqual(other,[])
                self.assertEqual(len(n.rows("action")),0)
                self.assertIn("type=idle",reqs[0]["answer"])
            proof["revoked"]=r.authority(dict(account=account,visible=False,contact=False,reason="withdrawal"))
            with self.assertRaisesRegex(Rejected,"account_access"):
                experience.relations(r.db,account)
            self.assertTrue(experience.quarantined(r.db))
            self.assertEqual(state_digest(r.db),replay(c)["digest"])
            proof["replay_matches"]=True
        return proof

    def test_T03_T04_T05_T08_T10_T12_source_changes_action_without_contact_permission(self):
        group=[]
        for arm in ("explicit","hypothesis","no_background","no_error"):
            with tempfile.TemporaryDirectory() as loc, Native(loc) as n:
                group.append(self.pair(arm,n,350021))
        self.assertEqual(len({t["text"] for t in group}),1)
        save("t10-relation-chain.json",group)
