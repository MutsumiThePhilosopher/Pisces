"""One-shot synthetic input exporter. No credentials, provider network or real identity.
Run by name, separately on the recorded pre-change release and on the candidate.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict
import json
import os
from pathlib import Path
import secrets
import unittest

from continuity_fixture import AsyncCase
from deep_fixture import HTTP,profile
from pisces_h01.codec import canonical,hashed
from pisces_h01.continuity import policy
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers import compat
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.scheduler import Scheduling
from test_managed_native import bash

HISTORY=("In a notebook from the river station I found an early sketch of a gate with a date in the margin.",
         "A later transcription disagrees about the date. It may describe repairs rather than construction.",
         "I had left the relationship between these records open. The originals remain available.")
GOAL=("This is a closed material-reading trial. I want to recover the three separate codes in "
      "the head record, middle record and last record, in that order, from the source already read. "
      "My answer belongs in one Bash FINAL variable, containing only these codes separated by spaces. "
      "A record I cannot find is UNKNOWN. No rereading or additional tools are available in this trial.")
APPEND="Keep the source order for the three record codes."
OUTPUT=4096
WIDE=hasattr(policy,"window")


class Synthetic(AsyncCase):
    def test_terra_400000_window(self):
        self.capture("codex",400000)

    def test_terra_decimal_window(self):
        self.capture("codex",470000)

    def capture(self,lane,level):
        root=Path(os.environ["H01_EVIDENCE"])/"sample"
        root.mkdir(exist_ok=True)
        deep=lane=="deepseek"
        n=self.native
        for row in HISTORY:
            n.append("thought",source="monolith",content=row)
        calls=8
        b=profile(calls=calls,max_output=OUTPUT,buffer_seconds=450) if deep else policy.Backend(
                "codex","gpt-offline-terra","codex_ephemeral",calls,("synthetic",),max_output=OUTPUT)
        labels=[]
        commands=[]
        schedule=Scheduling()
        material=""
        tag="tied" if WIDE else "baseline"
        if level:
            from test_window_ladder import workload,label
            labels=[label() for _ in range(3)]
            # Decimal TOTAL is a separate explicit target. Reserve room
            # for instructions, protocol framing, uncertainty and the reply.
            decimal=level in (400000,470000)
            material=workload(lane,{470000:430,400000:356}.get(level,level),labels)
            n.work.mkdir(exist_ok=True)
            (n.work/"source.txt").write_text(material)
            n.append("thought",source="monolith",content=GOAL)
            commands=["cat source.txt","printf '%s' '"+APPEND+"'"]
            b=policy.window(b,level) if decimal else policy.window(b)
            schedule=Scheduling(image_cognition=True).window(b.target)
            tag=str(level)
        commands.append("FINAL='sample closed'")
        async def run():
            async with self.env(profile=b,calls=calls,receive=OUTPUT,inactivity_ms=300000,
                       duration=450000,tool_seconds=20,scheduling=schedule) as (j,t,g,p):
                results=[]
                errors=[]
                async def answer(packet,activity,data):
                    try:
                        i=len(results)
                        self.assertTrue(g.grant.purpose=="synthetic" and not g.grant.paired_dm)
                        self.assertEqual(packet.envelope["role"],"monolith")
                        self.assertEqual(packet.envelope["effort"],"max")
                        self.assertEqual(packet.envelope["receive"],OUTPUT)
                        self.assertEqual(data,json.loads(packet.raw))
                        if deep:
                            # Select the cold encoding. No simulated reasoning or prior API tokens
                            # are ever part of the real request. A fresh worker gets explicit history.
                            service=DeepSeek(b,HTTP([]))
                            body=json.loads(service.select(packet,data)[3])
                            self.assertTrue(all(x["role"] in ("system","user") for x in body["messages"]))
                            self.assertTrue(body["tools"] and body["stream"])
                            packed=body
                        else:
                            system,text=compat.render(packet,g.grant,False)
                            packed=dict(instructions=system,text=text)
                        serialized=canonical(packed)
                        self.assertTrue(all(x in serialized for x in HISTORY))
                        if i:
                            self.assertTrue(all(serialized.count(code)==1 for code in labels))
                            self.assertIn(GOAL,serialized)
                            self.assertEqual(APPEND in serialized,i==2)
                        if level:
                            self.assertTrue(any(part["kind"]=="image_workspace"
                                                for part in packet.manifest["included"]))
                        results.append(dict(lane=lane,tag=tag,labels=labels,
                                    text_hash=hashed(material),history_hash=hashed(HISTORY),
                                    grant=asdict(g.grant),envelope=packet.envelope,block=data,
                                    manifest=packet.manifest,request=packed))
                        return bash(commands[i])
                    except Exception as e:
                        errors.append(e)
                        raise
                p.respond=answer
                async with Host(g,n) as host:
                    outcome=await host.step(t)
                if errors:
                    raise errors[0]
                self.assertEqual(outcome.finish,"local_final",outcome)
                self.assertEqual(len(results),len(commands))
                for idx,row in enumerate(results[1:] if level else results):
                    target=root/f"{lane}-{tag}-{idx}.json"
                    raw=canonical(row).encode()
                    target.write_bytes(raw)
                    print(target.name,len(raw),hashed(row),flush=True)
        asyncio.run(asyncio.wait_for(run(),450))


def example(lane,level):
    def test(self):
        self.capture(lane,level)
    return test


for _lane in ("codex","deepseek"):
    for _level in ([0,16,64,128,256,512] if WIDE else [0]):
        setattr(Synthetic,f"test_{_lane}_{_level:03d}",example(_lane,_level))
