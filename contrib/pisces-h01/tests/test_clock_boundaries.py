"""Clock control never constitutes evidence. All clocks and peers are synthetic."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from continuity_fixture import AsyncCase,invoke,message
from pisces_h01.codec import Rejected,canonical,millis
from pisces_h01.continuity.cognitiond import maintenance
from pisces_h01.continuity.journal import Journal,replay
from pisces_h01.continuity.native import Host
from sandbox import focus,period_span as span
from test_managed_native import bash
from test_prediction import event,forecast,item,result
from test_workspace import continuity


class Clocks(AsyncCase):
    def test_C15_M07_expiry_never_reopens_on_wall_correction(self):
        self.clock.t=millis()
        uptime=[10.]
        async def run(j,t,g,p):
            self.assertEqual(g.controls.left(),120000)
            uptime[0]+=5
            self.clock.advance(-3600_000)
            self.assertEqual(g.controls.left(),115000)
            self.clock.advance(3600_000+120001)
            self.assertEqual(g.controls.status(),"expired")
            self.clock.advance(-120001)
            self.assertEqual(g.controls.status(),"expired")
            with self.assertRaisesRegex(Rejected,"not_permitted"):
                await g.submit(invoke(t))
            self.assertFalse(g.ledger.current() or p.calls)
        self.drive(run,clock=dict(now=self.clock,monotonic=lambda:uptime[0]))

    def test_C15_M01_forward_gap_partial_revision_late_evidence_and_reverse_gap(self):
        self.clock.t=start=millis()
        ticks=[41.]
        elapsed=lambda:ticks[0]
        def owner():
            j=Journal(self.control,clock=self.clock,monotonic=elapsed)
            return self.env(journal=j,options=dict(workspace=True),
                            clock=dict(now=self.clock,monotonic=elapsed))
        with self.open() as r:
            pid=forecast(r,event(value="arrived"),horizon=1000)
        provisional="preliminary"+secrets.token_hex(5)
        corrected="corrected"+secrets.token_hex(5)
        async def run():
            async with owner() as (j,tid,g,p):
                part=replace(message(tid,12,provisional,phase="partial"),
                             occurred=start,coverage="provisional",uncertainty_ms=50)
                await g.inbox.receive(part)
                self.assertEqual(len(g.ledger.current()),0)
            old=j.events[j.frontier]
            self.clock.advance(5200)
            ticks[0]+=0.010
            # New owner, no consumer online during the gap. Time alone must not refute.
            async with owner() as (j,unused,g,p):
                self.assertNotEqual(old["boot"],j.boot)
                tick=await asyncio.to_thread(maintenance,j,g.cfg,g.controls)
                self.assertFalse(tick["backlog"])
                with self.open() as r:
                    self.assertEqual(result(r,pid)["status"],"expired_unobserved")
                    self.assertIsNone(result(r,pid)["brier"])
                self.assertFalse(g.ledger.current() or self.native.rows("action"))
                final=replace(part,revision=2,content=corrected,phase="final",coverage="sample",
                              occurred=start+750)
                await g.inbox.receive(final)
                with self.open() as r:
                    seen=r.signal("result","job","arrived",occurred_at=start+830)
                    self.assertEqual(result(r,pid)["evidence"],[seen])
                    history=[x["status"] for x in item(r,pid)["history"]]
                    self.assertEqual(history,["expired_unobserved","verified"])
                observed=[]
                async def read(packet,active,q):
                    data=continuity(q)
                    gap=data["orientation"]["gap"]
                    self.assertEqual(gap["coverage"],"unknown")
                    self.assertFalse(gap["clock_backwards"])
                    self.assertEqual(gap["last_record"],old["ingested"])
                    self.assertEqual(gap["opened"]-gap["last_record"],5200)
                    raw=canonical(data)
                    self.assertNotIn(provisional,raw)
                    received,=[x["content"] for x in data["deltas"] if x["source"]=="instrument"]
                    self.assertEqual(received,corrected)
                    self.assertEqual(packet.manifest["shown"],[final.id])
                    observed.append(gap)
                    return bash("printf '%s' "+received+" > current\nFINAL='saved the revision'")
                p.respond=read
                async with Host(g,self.native) as h:
                    outcome=await h.step(tid)
                    self.assertEqual((outcome.code,outcome.finish),(0,"local_final"),outcome)
                self.assertEqual((self.native.work/"current").read_text(),corrected)
                self.assertEqual(len(observed),1)
                self.assertEqual(len(j.items("action")),1)
                sequence=len(j.order)
            # A different monotonic origin after a restart is not an elapsed wall duration.
            self.clock.advance(-7200_000)
            ticks[0]=1.
            async with owner() as (j,unused,g,p):
                self.clock.advance(1200)
                ticks[0]+=.25
                outcome=await g.submit(invoke(tid))
                self.assertTrue(outcome.usable)
                info=continuity(p.calls[-1][1])["orientation"]
                self.assertEqual(info["clock"],dict(wall_delta_ms=1200,elapsed_ms=250,
                                                      wall_minus_elapsed_ms=950))
                gap=info["gap"]
                self.assertTrue(gap["clock_backwards"])
                self.assertEqual(gap["coverage"],"unknown")
                self.assertEqual(gap["last_record"]-gap["opened"],7200_000)
                self.assertGreater(len(j.order),sequence)
                self.assertEqual(len(j.items("action")),1)
                self.assertEqual(len(j.items("inbox")),2)
                self.assertNotIn(provisional,canonical(p.calls[-1][1]))
                with self.open() as r:
                    self.assertEqual(result(r,pid)["status"],"verified")
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            if os.environ.get("H01_EVIDENCE"):
                evidence=dict(synthetic_clock=True,external=False,coverage=[observed[0]["coverage"],
                    gap["coverage"]],forward_ms=observed[0]["opened"]-observed[0]["last_record"],
                    reverse_ms=gap["opened"]-gap["last_record"],history=history,
                    partial_used=False,correction_used=True,real_actions=len(j.items("action")),
                    same_thread=True,epochs=j.epoch,replay_matches=True)
                (Path(os.environ["H01_EVIDENCE"])/"time-gap.json").write_text(
                    json.dumps(evidence,sort_keys=True,indent=2)+"\n")
        asyncio.run(asyncio.wait_for(run(),90))


class OutsideClocks(unittest.TestCase):
    def test_C15_C13_outer_owner_and_block_remember_expiration_independently(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp)/"slot"
            (base/"checkpoints/v1").mkdir(parents=True)
            (base.parent/"slot.interval").mkdir()
            (base.parent/"slot.interval/closed").touch()
            wall=[1800000000]
            elapsed=[21.]
            now=lambda:wall[0]
            mono=lambda:elapsed[0]
            # Only the two clock sources are replaced. No consent parser or startup.
            parent=span.Span.__new__(span.Span)
            parent.obj=dict(until=wall[0]+12000)
            parent.deadline=elapsed[0]+12000
            parent._expired=False
            with patch.object(span.time,"time",now),patch.object(span.time,"monotonic",mono):
                block=focus.Period(str(base),base,{},real=False,clock=now,elapsed=mono)
                block.span_remaining=parent.remaining
                self.assertEqual(block.cause(),"")
                elapsed[0]+=1
                wall[0]+=10801
                self.assertEqual(block.cause(),"deadline")
                self.assertGreater(parent.remaining(),0)
                wall[0]-=10800
                self.assertEqual(block.cause(),"deadline")
                self.assertLessEqual(block.left(),0)
                other=focus.Period(str(base),base,{},real=False,clock=now,elapsed=mono)
                other.span_remaining=parent.remaining
                self.assertEqual(other.cause(),"")
                wall[0]+=12000
                self.assertEqual(other.cause(),"deadline")
                wall[0]-=12000
                self.assertLessEqual(parent.remaining(),0)
                self.assertEqual(other.cause(),"deadline")
