"""Ablate only portable detail, in new isolated homes with the same synthetic material.

Both adapters are exercised at the gateway. No login or provider access. The
scripted wire peer reads only the request, so this measures transfer and action
eligibility, never genuine model comprehension.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import time
import unittest

from continuity_fixture import AsyncCase,Provider
from deep_fixture import HTTP,chat,profile
from pisces_h01.codec import canonical,hashed
from pisces_h01.continuity.context import SHARED,BOUNDARY
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.migration import Transfer,expected
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.threads import Threads
from test_managed_native import bash
from test_transfer import material,target_view


def branches(seed,direction):
    return [hashlib.sha256(f"{seed}/{direction}/{n}".encode("ascii")).hexdigest()[:20]
            for n in range(2)]


class PairedTransfer(unittest.TestCase):
    def test_M01_M08_M09_X2_X3_two_direction_detail_ablation(self):
        seed=os.environ.get("H01_TRANSFER_SEED") or secrets.token_hex(10)
        self.assertRegex(seed,r"^[a-f0-9]{20}$")
        arms=[]
        for short in (False,True):
            with self.subTest(abbreviated=short):
                case=AsyncCase()
                self.addCleanup(case.doCleanups)
                case.setUp()
                records=self.arm(case,seed,short)
                self.assertEqual([x["target"] for x in records],["deepseek","codex"])
                arms.append(dict(arm="X3" if short else "X2",observed=records))
                case.doCleanups()
        self.assertEqual(len(arms),2)
        for a,b in zip(arms[0]["observed"],arms[1]["observed"]):
            self.assertEqual(a["material_hash"],b["material_hash"])
            self.assertNotEqual(a["action_value_hash"],b["action_value_hash"])
            self.assertTrue(a["retained"] and not b["retained"])
        if os.environ.get("H01_EVIDENCE"):
            result=dict(schema="pisces.transfer.pair/1",seed=seed,arms=arms,
                        external=False,native=True,real_workspace=True,peers="simulated",
                        concurrency=1,requests_per_arm=5,provider_billing=None)
            p=Path(os.environ["H01_EVIDENCE"])/"transfer-pair.json"
            p.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")

    def arm(self,case,seed,short):
        systems=[]
        seen=[]
        records=[]
        delegated="start"
        opaque=secrets.token_hex(10)
        def receive(focus,raw):
            view=focus["workset"]
            values=view.get("material",{}).get("open",[])
            seen.append((delegated,list(values),raw))
            if delegated=="probe":
                return canonical(expected(focus))
            self.assertEqual(delegated,"apply")
            # Each leg must create its own file, even if both named branches were lost.
            page=view.get("page",view.get("material",{}).get("page"))
            self.assertIn(page,("outward","return"))
            if not values:
                return bash("printf '%s' unresolved > "+page+"\nFINAL='no detail available'")
            self.assertEqual(len(values),2)
            self.assertTrue(all(re.fullmatch("[a-f0-9]{20}",x) for x in values))
            return bash("printf '%s' "+values[1]+" > "+page+"\nFINAL='compared alternatives'")

        async def codex(pkt,activity,q):
            self.assertNotIn(opaque,canonical(q))
            if delegated=="start":
                systems.append(q["system"].removeprefix(SHARED+"\n\n"+BOUNDARY+"\n\n"))
                return bash("FINAL='an open question'")
            return receive(material(q),canonical(q))

        def flash(calls):
            return chat(receive(target_view(calls[-1]),canonical(calls[-1])),opaque=opaque)

        async def exercise(j,tid,g,p):
            nonlocal delegated
            link=HTTP(flash)
            deep=g.providers["deepseek"]=DeepSeek(profile(),link)
            self.assertFalse(link.external or p.external)
            async with Host(g,case.native) as host:
                start=await host.step(tid)
                self.assertEqual((start.finish,len(start.units)),("local_final",1))
                move=Transfer(g)
                for target in ("deepseek","codex"):
                    thread=Threads(j)
                    choices=branches(seed,target)
                    page="outward" if target=="deepseek" else "return"
                    self.assertFalse((case.native.work/page).exists())
                    thread.revise(tid,thread.get(tid)[0].version,dict(open=choices,page=page))
                    delegated="probe"
                    before=len(j.items("action"))
                    clock=time.monotonic_ns()
                    test=await move.move(tid,target,systems[0],abbreviated=short)
                    elapsed=(time.monotonic_ns()-clock)//1_000_000
                    self.assertFalse(g.valid(j.get("unit",test).data))
                    self.assertEqual(len(j.items("action")),before)
                    delegated="apply"
                    result=await host.step(tid)
                    if link.failure:
                        raise link.failure
                    self.assertEqual((result.finish,len(result.units)),("local_final",1))
                    self.assertEqual([row[0] for row in seen[-2:]],["probe","apply"])
                    for _,visible,raw in seen[-2:]:
                        self.assertEqual(visible,[] if short else choices)
                        self.assertEqual([mark in raw for mark in choices],[not short]*2)
                    actual=(case.native.work/page).read_text()
                    self.assertEqual(actual,"unresolved" if short else choices[1])
                    self.assertEqual(len(j.items("action")),before+1)
                    units=[j.get("unit",u).data for u in [test,result.units[0]]]
                    self.assertTrue(all(x["provider"]==target and x["thread"]==tid and
                        x["accounting"]=="known" and x["state"]=="completed" for x in units))
                    records.append(dict(target=target,retained=actual==choices[1],
                        material_hash=hashed(choices),action_value_hash=hashed(actual),probe_ms=elapsed,
                        probe_acted=False,simulated_usage=[x["receipt"]["usage"] for x in units],
                        transfer_to_effect_ms=(time.monotonic_ns()-clock)//1_000_000))
                self.assertEqual(len(g.ledger.current()),5)
                self.assertEqual(len(j.items("thread")),1)
                self.assertEqual(len(link.calls),2)
                self.assertFalse(deep.transcripts)
                self.assertEqual(replay(case.control).checksum(),j.checksum())
        case.drive(exercise,respond=codex,extra=(Provider(profile()),))
        return records
